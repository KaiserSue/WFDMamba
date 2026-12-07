import torch
from torch.nn.functional import cross_entropy
from timm.utils import dispatch_clip_grad

from util.net import reduce_tensor
from util.util import log_msg, update_log_term

from . import TRAINER
from ._base_trainer import BaseTrainer


@TRAINER.register_module
class CLSTrainer(BaseTrainer):
    def set_input(self, inputs):
        self.imgs = inputs['img'].to(self.device, non_blocking=True)
        self.targets = inputs['target'].to(self.device, non_blocking=True)
        self.bs = self.imgs.size(0)

    def forward(self, net=None):
        net = self.net if net is None else net
        self.outputs = {'out': net(self.imgs)}

    def backward_term(self, loss, optim):
        optim.zero_grad(set_to_none=True)
        if self.loss_scaler is not None:
            self.loss_scaler(
                loss, optim, clip_grad=self.cfg.loss.clip_grad,
                parameters=self.net.parameters(), create_graph=self.cfg.loss.create_graph,
            )
        else:
            loss.backward(retain_graph=self.cfg.loss.retain_graph)
            if self.cfg.loss.clip_grad is not None:
                dispatch_clip_grad(self.net.parameters(), value=self.cfg.loss.clip_grad)
            optim.step()

    def optimize_parameters(self):
        if self.mixup_fn is not None:
            self.imgs, self.targets = self.mixup_fn(self.imgs, self.targets)
        with self.amp_autocast():
            self.forward()
            logits = self.outputs['out']
            loss = self.loss_terms['CE'](logits, self.targets)
        invalid = (~(torch.isfinite(loss) & torch.isfinite(logits).all())).float()
        if reduce_tensor(invalid, self.world_size, sum_avg=False).item():
            raise FloatingPointError('WFDMamba produced non-finite training logits or loss')
        self.backward_term(loss, self.optim)
        self._update_ema()
        value = reduce_tensor(loss, self.world_size).item()
        update_log_term(self.log_terms['CE'], value, 1, self.master)
        return value

    @torch.no_grad()
    def get_val_loss(self):
        loss_sum = cross_entropy(self.outputs['out'], self.targets, reduction='sum')
        invalid = (~torch.isfinite(loss_sum)).float()
        if reduce_tensor(invalid, self.world_size, sum_avg=False).item():
            raise FloatingPointError('WFDMamba produced a non-finite validation loss')
        reduced_loss = reduce_tensor(loss_sum, self.world_size, sum_avg=False)
        sample_count = reduce_tensor(self.bs, self.world_size, sum_avg=False)
        return reduced_loss.item(), int(sample_count.item()), True

    @torch.no_grad()
    def test(self):
        top1, top5, _, _ = self.test_net(self.net, name='net', collect_loss=True)
        first_validation = self.epoch <= min(
            self.cfg.trainer.test_start_epoch, self.cfg.trainer.test_per_epoch,
        )
        self.is_best = first_validation or top1 > max(self.topk_recorder['net_top1'], default=-1)
        self.topk_recorder['net_top1'].append(top1)
        self.topk_recorder['net_top5'].append(top5)
        msg = f"Max [top1: {max(self.topk_recorder['net_top1']):.3f}]"
        if self.net_E is not None:
            top1_ema, top5_ema, _, _ = self.test_net(self.net_E, name='net_E')
            self.topk_recorder['net_E_top1'].append(top1_ema)
            self.topk_recorder['net_E_top5'].append(top5_ema)
            msg += f" [top1-ema: {max(self.topk_recorder['net_E_top1']):.3f}]"
        log_msg(self.logger, msg)
