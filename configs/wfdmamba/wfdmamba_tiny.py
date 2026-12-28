from argparse import Namespace as _Namespace
from timm.data.constants import IMAGENET_DEFAULT_MEAN as _IMAGENET_DEFAULT_MEAN
from timm.data.constants import IMAGENET_DEFAULT_STD as _IMAGENET_DEFAULT_STD
import torchvision.transforms.functional as _F
# =========> shared <=================================
seed = 42
size = 224
epoch_full = 10
warmup_epochs = 5
test_start_epoch = 1
batch_size = 128
lr = 1.5e-4
weight_decay = 0.05
nb_classes = 100

# =========> dataset <=================================
data = _Namespace()
data.type = 'DefaultCLS'
data.root_dir = '/home/kaiser/dl_project/data/cifar100'
data.train_subdir = 'train'
data.val_subdir = 'val'
data.test_subdir = 'test'
data.root = data.root_dir
data.loader_type = 'pil'
data.sampler = 'naive'
data.nb_classes = nb_classes
data.train_transforms = [
    dict(type='timm_create_transform', input_size=size, is_training=True, color_jitter=0.4,
         auto_augment='rand-m9-mstd0.5-inc1', interpolation='random', mean=_IMAGENET_DEFAULT_MEAN, std=_IMAGENET_DEFAULT_STD,
         re_prob=0.25, re_mode='pixel', re_count=1),
]
data.test_transforms = [
    dict(type='Resize', size=int(size / 0.875), interpolation=_F.InterpolationMode.BICUBIC),
    dict(type='CenterCrop', size=size),
    dict(type='ToTensor'),
    dict(type='Normalize', mean=_IMAGENET_DEFAULT_MEAN, std=_IMAGENET_DEFAULT_STD, inplace=True),
]
# =========> model <=================================
model = _Namespace()
model.name = 'WFDMamba'
model.global_ratio = (0.25, 0.5, 0.75)  # FFT channel fractions when if_spilt=on
model.model_kwargs = dict(checkpoint_path='', num_classes=data.nb_classes, stage_depths=(1, 2, 1))

# =========> optimizer <=================================
optim = _Namespace()
optim.lr = lr
optim.optim_kwargs = dict(name='adamw', betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, amsgrad=False)
# =========> trainer <=================================
trainer = _Namespace()
trainer.name = 'CLSTrainer'
trainer.checkpoint = 'runs/wfdmamba/tiny_cifar100_fmobile'
trainer.resume_dir = ''
trainer.logdir_name = None
trainer.cuda_deterministic = False
trainer.epoch_full = epoch_full
trainer.scheduler_kwargs = dict(
    name='cosine', lr_noise=None, noise_pct=0.67, noise_std=1.0, noise_seed=42, lr_min=lr / 1e2,
    warmup_lr=lr / 1e3, warmup_iters=-1, cooldown_iters=0, warmup_epochs=warmup_epochs, cooldown_epochs=0, use_iters=True,
    patience_iters=0, patience_epochs=0, decay_iters=0, decay_epochs=0, cycle_decay=0.1,)

trainer.data = _Namespace()
trainer.data.batch_size = batch_size
trainer.data.batch_size_per_gpu = None
trainer.data.batch_size_test = None
trainer.data.batch_size_per_gpu_test = batch_size
trainer.data.num_workers_per_gpu = 8
trainer.data.drop_last = True
trainer.data.pin_memory = True
trainer.data.persistent_workers = False

trainer.mixup_kwargs = dict(
    mixup_alpha=0.5, cutmix_alpha=0.5, cutmix_minmax=None, prob=1, switch_prob=0.5,
    mode='batch', correct_lam=True, label_smoothing=0.1, num_classes=data.nb_classes)


trainer.test_start_epoch = test_start_epoch
trainer.test_per_epoch = 5
trainer.save_per_epoch = 20
trainer.find_unused_parameters = False
trainer.sync_BN = 'none'  # [none, native, timm]
trainer.dist_BN = '' # [ , reduce, broadcast], valid when sync_BN is 'none'
trainer.scaler = 'native'  # [none, native]
trainer.ema = 0.9998  # Set to 0 to disable EMA.

# =========> loss <=================================
loss = _Namespace()
loss.loss_terms = [
    dict(type='SoftTargetCE', name='CE', lam=1.0, fp32=True),
]

loss.clip_grad = 5.0
loss.create_graph = False
loss.retain_graph = False

# =========> logging <=================================
logging = _Namespace()
logging.log_terms_train = [
    dict(name='batch_t', fmt=':>5.3f', add_name='avg'),
    dict(name='data_t', fmt=':>5.3f'),
    dict(name='optim_t', fmt=':>5.3f'),
    dict(name='lr', fmt=':>7.6f'),
    dict(name='CE', fmt=':>5.3f', add_name='avg'),
]
logging.log_terms_test = [
    dict(name='batch_t', fmt=':>5.3f', add_name='avg'),
    dict(name='top1_cnt', fmt=':>6.0f', show_name='sum'),
    dict(name='top5_cnt', fmt=':>6.0f', show_name='sum'),
    dict(name='top_all', fmt=':>6.0f', show_name='sum'),
]
logging.train_reset_log_per = 50
logging.train_log_per = 50
logging.test_log_per = 50
