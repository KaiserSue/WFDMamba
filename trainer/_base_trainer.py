import os
import copy
import shutil
import datetime
import math
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import Optional
import torch
from util.util import makedirs, log_cfg, able, log_msg, get_log_terms, update_log_term, accuracy
from util.net import get_timepc, reduce_tensor
from optim.scheduler import get_scheduler
from data import get_loader
from model import WFDMamba
from model._wfdmamba_blocks import FrequencyGuidedSS2D
from model.deployment import fold_reparameterized_layers
from optim import get_optim
from loss import get_loss_terms
from timm.data import Mixup

from torch.nn.parallel import DistributedDataParallel as NativeDDP

from timm.layers.norm_act import convert_sync_batchnorm as TIMMSyncBN
from util.net import get_loss_scaler, get_autocast, distribute_bn

from . import TRAINER
from .loss_recorder import LossRecorder
from ._metrics_history import EpochMetrics, EpochValidation, MetricsHistory
from ._model_logging import log_model_configuration, log_model_stats


def build_network(cfg):
    return WFDMamba(cfg.model_kwargs['num_classes'], stage_depths=cfg.model_kwargs['stage_depths'])


def build_model(cfg, weights=None, *, fft_alpha=0.2):
    if cfg.name != 'WFDMamba':
        raise ValueError(f'Unsupported model: {cfg.name}')
    net = build_network(cfg)
    for branch in net.modules():
        if isinstance(branch, FrequencyGuidedSS2D):
            branch.frequency_scale.alpha = fft_alpha
    if weights:
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        net.load_state_dict(checkpoint['net'], strict=True)
    return net


@TRAINER.register_module
class BaseTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.master, self.logger, self.writer = cfg.master, cfg.logger, cfg.writer
        self.local_rank, self.rank, self.world_size = cfg.local_rank, cfg.rank, cfg.world_size
        self.device = torch.device('cuda', self.local_rank)
        if cfg.model.model_kwargs['num_classes'] != cfg.data.nb_classes:
            raise ValueError('Model and dataset class counts must match')
        if cfg.trainer.mixup_kwargs['prob'] and cfg.trainer.mixup_kwargs['num_classes'] != cfg.data.nb_classes:
            raise ValueError('Mixup and dataset class counts must match')
        self.ema = cfg.trainer.ema
        if not 0 <= self.ema < 1:
            raise ValueError('trainer.ema must be in [0, 1)')
        if cfg.trainer.scaler not in ('none', 'native'):
            raise ValueError('trainer.scaler must be none or native')
        if cfg.trainer.test_per_epoch < 1 or cfg.trainer.save_per_epoch < 1:
            raise ValueError('Validation and checkpoint intervals must be positive')
        weights = cfg.weights or cfg.model.model_kwargs['checkpoint_path']
        log_msg(self.logger, f'==> Building {cfg.model.name} on {self.device}')
        self.net = build_model(cfg.model, weights, fft_alpha=cfg.fft_alpha).to(self.device)
        self.net.eval()
        if self.master:
            log_model_configuration(self.logger, self.net, cfg.cfg_path, cfg.size)
            log_model_stats(self.logger, self.net, cfg.size)
        self.dist_BN = cfg.trainer.dist_BN
        if cfg.dist and cfg.trainer.sync_BN != 'none':
            self.dist_BN = ''
            log_msg(self.logger, f'==> Synchronizing BN by {cfg.trainer.sync_BN}')
            syncbn_dict = {'native': torch.nn.SyncBatchNorm.convert_sync_batchnorm,
                           'timm': TIMMSyncBN}
            self.net = syncbn_dict[cfg.trainer.sync_BN](self.net)
        log_msg(self.logger, '==> Creating optimizer')
        cfg.optim.lr *= cfg.trainer.data.batch_size / 512
        cfg.trainer.scheduler_kwargs['lr_min'] *= cfg.trainer.data.batch_size_per_gpu * self.world_size / 512
        cfg.trainer.scheduler_kwargs['warmup_lr'] *= cfg.trainer.data.batch_size_per_gpu * self.world_size / 512
        self.optim = get_optim(cfg, self.net, lr=cfg.optim.lr)
        self.amp_autocast = get_autocast(cfg.trainer.scaler)
        self.loss_scaler = get_loss_scaler(cfg.trainer.scaler)
        if cfg.dist:
            self.net = NativeDDP(self.net, device_ids=[cfg.local_rank],
                                 find_unused_parameters=cfg.trainer.find_unused_parameters)
        self.net_E = copy.deepcopy(self.model).eval().requires_grad_(False) if self.ema else None
        loss_terms = cfg.loss.loss_terms
        if not cfg.trainer.mixup_kwargs['prob']:
            loss_terms = [
                dict(type='LabelSmoothingCE', name=term['name'], lam=term['lam'],
                     smoothing=cfg.trainer.mixup_kwargs['label_smoothing'])
                if term['type'] == 'SoftTargetCE' else term
                for term in loss_terms
            ]
        self.loss_terms = get_loss_terms(loss_terms, device=self.device)
        cfg.logdir_train, cfg.logdir_test = f'{cfg.logdir}/show_train', f'{cfg.logdir}/show_test'
        if self.master:
            makedirs([cfg.logdir_train, cfg.logdir_test], exist_ok=True)
        log_msg(self.logger, "==> Loading dataset: {}".format(cfg.data.type))
        self.topk5 = True if cfg.data.nb_classes > 5 else False
        self.train_loader, self.test_loader = get_loader(cfg)
        cfg.data.train_size, cfg.data.test_size = len(self.train_loader), len(self.test_loader)
        cfg.data.train_length, cfg.data.test_length = len(self.train_loader.dataset), len(self.test_loader.dataset)
        # Mixup or Cutmix
        self.mixup_fn = Mixup(**cfg.trainer.mixup_kwargs) if cfg.trainer.mixup_kwargs['prob'] > 0 else None
        if self.mixup_fn is not None:
            batch_size = self.train_loader.batch_size
            sample_count = len(self.train_loader.sampler)
            if batch_size % 2 or (not self.train_loader.drop_last and sample_count % batch_size % 2):
                raise ValueError('Mixup/CutMix requires even training batches. Check batch size and drop_last.')
        self.scheduler = get_scheduler(cfg, self.optim)
        self.topk_recorder = cfg.trainer.topk_recorder
        self.loss_recorder = LossRecorder(cfg.logdir_train, logger=self.logger) if self.master else None
        if self.master:
            self.epoch_train_loss_sum = 0.0
            self.epoch_train_loss_count = 0
            self.epoch_train_loss_valid = True
        if not hasattr(cfg, 'plot') or cfg.plot is None:
            cfg.plot = Namespace()
        if not hasattr(cfg.plot, 'loss_dir') or cfg.plot.loss_dir is None:
            cfg.plot.loss_dir = cfg.logdir_train
        if not hasattr(cfg.plot, 'loss_filename') or not cfg.plot.loss_filename:
            cfg.plot.loss_filename = 'train_loss.jpg'
        self.loss_output_dir = cfg.plot.loss_dir if cfg.plot.loss_dir else cfg.logdir_train
        self.loss_txt_path = os.path.join(self.loss_output_dir, 'train_loss.txt')
        self.iter, self.epoch = cfg.trainer.iter, cfg.trainer.epoch
        self.iter_full, self.epoch_full = cfg.trainer.iter_full, cfg.trainer.epoch_full
        if not cfg.data.train_size or not cfg.data.test_size:
            raise ValueError('Training and validation each require at least one batch')
        if self.epoch_full < 1 or self.epoch > self.epoch_full:
            raise ValueError('trainer.epoch_full must include the restored epoch')
        self.nan_or_inf_cnt = 0
        self.checkpoint_metrics = None
        if cfg.trainer.resume_dir:
            state = torch.load(weights, map_location='cpu', weights_only=True)
            if self.net_E is not None:
                self.net_E.load_state_dict(state['net_E'], strict=True)
            self.optim.load_state_dict(state['optimizer'])
            self.scheduler.load_state_dict(state['scheduler'])
            if self.loss_scaler is not None:
                self.loss_scaler.load_state_dict(state['scaler'])
            self.cfg.task_start_time = get_timepc() - state['total_time']
            self.nan_or_inf_cnt = state.get('nan_or_inf_cnt', 0)
            if cfg.mode == 'train' and 'epoch_metrics' in state:
                self.checkpoint_metrics = state['epoch_metrics']
                if self.checkpoint_metrics is None:
                    raise ValueError('epoch_metrics must contain a versioned history')
        self.train_mode = cfg.mode == 'train'
        log_cfg(self.cfg)

    @property
    def model(self):
        return self.net.module if isinstance(self.net, NativeDDP) else self.net

    def reset(self, isTrain=True, train_mode=True, prefix=None):
        self.isTrain = isTrain
        self.net.train() if train_mode else self.net.eval()
        self.log_terms, self.progress = get_log_terms(
            able(self.cfg.logging.log_terms_train, isTrain, self.cfg.logging.log_terms_test),
            default_prefix=(prefix if prefix else ('Train' if isTrain else 'Test')))

    def scheduler_step(self, step):
        self.scheduler.step(step)
        update_log_term(self.log_terms.get('lr'), self.optim.param_groups[0]["lr"], 1, self.master)

    def set_input(self, inputs):
        pass

    def forward(self):
        pass

    def backward_term(self, loss_term, optim):
        pass

    @torch.no_grad()
    def _update_ema(self):
        if self.net_E is None:
            return
        for average, current in zip(self.net_E.state_dict().values(), self.model.state_dict().values()):
            if average.is_floating_point():
                average.lerp_(current, 1 - self.ema)
            else:
                average.copy_(current)

    def optimize_parameters(self) -> Optional[float]:
        return None

    def _accumulate_train_loss(self, batch_loss: Optional[float]) -> None:
        self.epoch_train_loss_count += 1
        if batch_loss is None or not math.isfinite(batch_loss):
            self.epoch_train_loss_valid = False
            return
        self.epoch_train_loss_sum += batch_loss

    def _record_epoch_train_loss(self) -> Optional[float]:
        train_loss = None
        if self.epoch_train_loss_valid and self.epoch_train_loss_count > 0:
            train_loss = self.epoch_train_loss_sum / self.epoch_train_loss_count
            self.loss_recorder.append(self.epoch, train_loss)
        else:
            log_msg(self.logger, f'Skip training loss for epoch {self.epoch}: '
                                 'invalid batch loss or no training batches')
        self.epoch_train_loss_sum = 0.0
        self.epoch_train_loss_count = 0
        self.epoch_train_loss_valid = True
        return train_loss

    def _restore_metrics_history(self):
        self.loss_recorder.prepare_training_history(self.epoch)
        legacy_losses = {}
        if self.checkpoint_metrics is None:
            legacy_losses = dict(self.loss_recorder.get_sorted_items(self.epoch + 1))
        self.metrics_history = MetricsHistory.restore(
            self.epoch, self.checkpoint_metrics, self.topk_recorder, legacy_losses,
        )
        for prefix, model_name in (('net', 'Model'), ('net_E', 'EMA')):
            keys = (f'{prefix}_top1', f'{prefix}_top5')
            lengths = [len(self.topk_recorder.get(key, [])) for key in keys]
            if any(length != self.epoch for length in lengths):
                if prefix == 'net' or self.net_E is not None or any(lengths):
                    log_msg(self.logger, f'{model_name} accuracy history lengths {lengths} '
                                         f'do not match checkpoint epoch {self.epoch}; using placeholders in top.txt')
                for key in keys:
                    self.topk_recorder[key] = [0] * self.epoch

    def _record_epoch_metrics(self, train_loss: Optional[float], validation: Optional[EpochValidation]):
        self.is_best = False
        if validation is None:
            self.metrics_history.record(EpochMetrics(epoch=self.epoch, train_loss=train_loss))
            return
        self.metrics_history.record(EpochMetrics(
            epoch=self.epoch, train_loss=train_loss,
            val_top1=validation.top1, val_top5=validation.top5,
            val_loss=validation.loss, ema_top1=validation.ema_top1,
        ))
        best = self.metrics_history.best_top1('net')
        self.is_best = best.epoch == self.epoch
        message = f'Max [top1: {best.top1:.3f} @ epoch {best.epoch}]'
        if self.net_E is not None:
            best_ema = self.metrics_history.best_top1('ema')
            message += f' [top1-ema: {best_ema.top1:.3f} @ epoch {best_ema.epoch}]'
        log_msg(self.logger, message)

    def post_update(self):
        if not self.cfg.trainer.mixup_kwargs or not self.isTrain:
            topk = (1, 5) if self.topk5 else (1, 1)
            if self.bs:
                _, (top1_cnt, top5_cnt, top_all) = accuracy(self.outputs['out'], self.targets, topk=topk)
            else:
                top1_cnt = top5_cnt = top_all = 0
            update_log_term(self.log_terms.get('top1_cnt'),
                            reduce_tensor(top1_cnt, self.world_size, mode='sum', sum_avg=False).clone().detach().item(),
                            1, self.master)
            update_log_term(self.log_terms.get('top5_cnt'),
                            reduce_tensor(top5_cnt, self.world_size, mode='sum', sum_avg=False).clone().detach().item(),
                            1, self.master)
            update_log_term(self.log_terms.get('top_all'),
                            reduce_tensor(top_all, self.world_size, mode='sum', sum_avg=False).clone().detach().item(),
                            1, self.master)

    def _finish(self):
        log_msg(self.logger, 'finish training')
        if not self.master:
            return
        output_path = self.loss_recorder.plot(
            self.loss_output_dir, self.cfg.plot.loss_filename, title='Train Loss', max_epoch=self.epoch + 1)
        if output_path:
            log_msg(self.logger, f'loss curve saved to {output_path}')
        self.loss_recorder.export_txt(self.loss_txt_path, max_epoch=self.epoch + 1)
        topk_list = [self.topk_recorder['net_top1'], self.topk_recorder['net_top5']]
        if self.net_E is not None:
            topk_list.extend([self.topk_recorder['net_E_top1'], self.topk_recorder['net_E_top5']])
        with open(Path(self.cfg.logdir) / 'top.txt', 'w') as handle:
            for scores in zip(*topk_list):
                handle.write(''.join(f'{score:3.5f}\t' for score in scores) + '\n')
        metrics_path = self.metrics_history.export(Path(self.cfg.logdir))
        log_msg(self.logger, f'metrics saved to {metrics_path}')

    def train(self):
        if self.master:
            self._restore_metrics_history()
        if self.epoch == self.epoch_full:
            self._finish()
            return
        self.reset(isTrain=True, train_mode=self.train_mode)
        self.train_loader.sampler.set_epoch(int(self.epoch)) if self.cfg.dist else None
        train_length = self.cfg.data.train_size
        train_loader = iter(self.train_loader)
        while self.epoch < self.epoch_full and self.iter < self.iter_full:
            self.scheduler_step(self.iter)
            # ---------- data ----------
            t1 = get_timepc()
            self.iter += 1
            train_data = next(train_loader)
            # 设置输入
            self.set_input(train_data)
            t2 = get_timepc()
            update_log_term(self.log_terms.get('data_t'), t2 - t1, 1, self.master)
            # ---------- optimization ----------
            batch_loss = self.optimize_parameters()
            if self.master:
                self._accumulate_train_loss(batch_loss)
            t3 = get_timepc()
            update_log_term(self.log_terms.get('optim_t'), t3 - t2, 1, self.master)
            update_log_term(self.log_terms.get('batch_t'), t3 - t1, 1, self.master)
            # ---------- log ----------
            if self.master:
                if self.iter % self.cfg.logging.train_log_per == 0:
                    msg = able(self.progress.get_msg(self.iter, self.iter_full, self.iter / train_length,
                                                     self.iter_full / train_length), self.master, None)
                    log_msg(self.logger, msg)
                    if self.writer:
                        for k, v in self.log_terms.items():
                            self.writer.add_scalar(f'Train/{k}', v.val, self.iter)
                        self.writer.flush()
            if self.iter % self.cfg.logging.train_reset_log_per == 0:
                self.reset(isTrain=True, train_mode=self.train_mode)
            # ---------- update train_loader ----------
            if self.iter % train_length == 0:
                self.epoch += 1
                train_loss = self._record_epoch_train_loss() if self.master else None
                if self.cfg.dist and self.dist_BN != '':
                    distribute_bn(self.net, self.world_size, self.dist_BN)
                    if self.net_E is not None:
                        distribute_bn(self.net_E, self.world_size, self.dist_BN)
                self.optim.sync_lookahead() if hasattr(self.optim, 'sync_lookahead') else None
                validation = None
                if (self.epoch == self.epoch_full or self.epoch >= self.cfg.trainer.test_start_epoch
                        or self.epoch % self.cfg.trainer.test_per_epoch == 0):
                    validation = self.test()
                else:
                    self.test_ghost()
                if self.master:
                    self._record_epoch_metrics(train_loss, validation)
                self.cfg.total_time = get_timepc() - self.cfg.task_start_time
                total_time_str = str(datetime.timedelta(seconds=int(self.cfg.total_time)))
                eta_time_str = str(
                    datetime.timedelta(seconds=int(self.cfg.total_time / self.epoch * (self.epoch_full - self.epoch))))
                log_msg(self.logger,
                        f'==> Total time: {total_time_str}\t Eta: {eta_time_str} \tLogged in \'{self.cfg.logdir}\'')
                self.save_checkpoint()
                self.reset(isTrain=True, train_mode=self.train_mode)
                self.train_loader.sampler.set_epoch(int(self.epoch)) if self.cfg.dist else None
                if self.epoch < self.epoch_full:
                    train_loader = iter(self.train_loader)
        self._finish()

    def _build_evaluation_model(self, net, name):
        distributed = isinstance(net, NativeDDP)
        source = net.module if distributed else net
        evaluation_model = copy.deepcopy(source).eval()
        if distributed and net.broadcast_buffers:
            group = net.process_group
            root = torch.distributed.get_global_rank(group, 0)
            for buffer_name, buffer in evaluation_model.named_buffers():
                if buffer_name not in net.parameters_to_ignore:
                    torch.distributed.broadcast(buffer, src=root, group=group)

        # The replacement convolutions initialize weights before copying the fused values.
        device = next(evaluation_model.parameters()).device
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            folded = fold_reparameterized_layers(evaluation_model)
        log_msg(self.logger, f'==> Deploy evaluation ({name}): folded {folded} Rep layers')
        return evaluation_model

    @torch.no_grad()
    def test_net(self, net, name='', vis=True, collect_loss=False):
        if collect_loss and not hasattr(self, 'get_val_loss'):
            raise AttributeError('collect_loss=True requires get_val_loss')
        self.reset(isTrain=False, train_mode=False)
        batch_idx = 0
        test_length = self.cfg.data.test_size
        test_loader = iter(self.test_loader)
        total_loss_sum = 0.0
        total_sample_cnt = 0
        loss_valid = True
        evaluation_model = self._build_evaluation_model(net, name)
        while batch_idx < test_length:
            t1 = get_timepc()
            batch_idx += 1
            self.set_input(next(test_loader))
            self.forward(evaluation_model)
            if self.cfg.dist:
                # Ignore the padding DistributedSampler adds when the split is uneven.
                remaining = (self.cfg.data.test_length + self.world_size - 1 - self.rank) // self.world_size
                valid = min(self.bs, max(0, remaining - (batch_idx - 1) * self.test_loader.batch_size))
                self.outputs['out'] = self.outputs['out'][:valid]
                self.targets = self.targets[:valid]
                self.bs = valid
            self.post_update()
            if collect_loss:
                batch_loss, batch_sample_cnt, batch_valid = self.get_val_loss()
                loss_valid = loss_valid and batch_valid
                if batch_valid and batch_sample_cnt > 0:
                    total_loss_sum += batch_loss
                    total_sample_cnt += batch_sample_cnt
            update_log_term(self.log_terms.get('batch_t'), get_timepc() - t1, 1, self.master)
            if self.master and (batch_idx % self.cfg.logging.test_log_per == 0 or batch_idx == test_length):
                msg = self.progress.get_msg(batch_idx, test_length, 0, 0, prefix=f'Test ({name})')
                if vis:
                    log_msg(self.logger, msg)
        top1 = self.log_terms.get('top1_cnt').sum * 100. / min(self.cfg.data.test_length,
                                                               self.log_terms.get('top_all').sum) if self.log_terms.get(
            'top_all').sum > 0 else 0
        top5 = self.log_terms.get('top5_cnt').sum * 100. / min(self.cfg.data.test_length,
                                                               self.log_terms.get('top_all').sum) if self.log_terms.get(
            'top_all').sum > 0 else 0
        avg_loss = None
        if collect_loss and loss_valid and total_sample_cnt > 0:
            avg_loss = total_loss_sum / total_sample_cnt
        if vis:
            loss_message = f' loss={avg_loss:.6f}' if avg_loss is not None else ''
            log_msg(self.logger, f'{name}: {top1:.3f} ({top5:.3f}){loss_message}')
        return top1, top5, avg_loss, loss_valid

    @torch.no_grad()
    def test(self):
        pass

    @torch.no_grad()
    def test_ghost(self):
        for top_name in ['net_top1', 'net_top5', 'net_E_top1', 'net_E_top5']:
            self.topk_recorder[top_name].append(0)

    def save_checkpoint(self):
        if self.master:
            checkpoint_info = {'net': self.model.state_dict(),
                               'net_E': self.net_E.state_dict() if self.net_E is not None else None,
                               'optimizer': self.optim.state_dict(),
                               'scheduler': self.scheduler.state_dict(),
                               'scaler': self.loss_scaler.state_dict() if self.loss_scaler else None,
                               'iter': self.iter,
                               'epoch': self.epoch,
                               'epoch_metrics': self.metrics_history.checkpoint_payload(),
                               'topk_recorder': self.topk_recorder,
                               'total_time': self.cfg.total_time,
                               'nan_or_inf_cnt': self.nan_or_inf_cnt}
            run_dir = Path(self.cfg.logdir)
            best_path = run_dir / f'best_epoch{self.epoch:03d}.pth'
            snapshots = [best_path] if self.is_best else []
            if self.epoch % self.cfg.trainer.save_per_epoch == 0:
                snapshots.append(run_dir / f'ckpt_{self.epoch}.pth')

            with tempfile.TemporaryDirectory(dir=run_dir, prefix='.checkpoint-') as directory:
                latest = Path(directory) / 'latest_ckpt.pth'
                torch.save(checkpoint_info, latest)
                for path in snapshots:
                    temporary = Path(directory) / path.name
                    shutil.copyfile(latest, temporary)
                    temporary.replace(path)
                latest.replace(run_dir / latest.name)
            if self.is_best:
                for previous in run_dir.glob('best_epoch*.pth'):
                    if previous != best_path:
                        previous.unlink()
        self.is_best = False

    # ======> run trainer <===========
    def run(self):
        log_msg(self.logger,
                f'==> Starting {self.cfg.mode}ing with {self.cfg.nnodes} nodes x {self.cfg.ngpus_per_node} GPUs')
        if self.cfg.mode == 'train':
            self.train()
        elif self.cfg.mode == 'test':
            self.test()
        else:
            raise NotImplementedError
