from argparse import Namespace


# Shared settings
mode = "train"
dist = False
size = 224
logdir = "runs/wfdmamba/tiny_cifar100"
epochs = 100
batch_size = 4
lr = 0.001
weight_decay = 0.01
nb_classes = 100

# Dataset
data = Namespace(
    type="DefaultCLS",
    loader_type="pil",
    root="/home/kaiser/dl_project/data/cifar100",
    train_subdir="train",
    val_subdir="val",
    nb_classes=nb_classes,
    train_transforms=[
        dict(type="Resize", size=(size, size)),
        dict(type="ToTensor"),
    ],
    test_transforms=[
        dict(type="Resize", size=(size, size)),
        dict(type="ToTensor"),
    ],
)

# Model
model = Namespace(name="WFDMamba", model_kwargs=dict(stage_depths=(1, 2, 1)))

# Optimizer
optim = Namespace(lr=lr, weight_decay=weight_decay)

# Trainer
trainer = Namespace(
    name="CLSTrainer",
    device="cuda:0",
    epochs=epochs,
    train_batches=None,
    val_batches=None,
    data=Namespace(
        batch_size_per_gpu=batch_size,
        batch_size_per_gpu_test=batch_size,
        num_workers_per_gpu=0,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    ),
)
