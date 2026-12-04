from argparse import Namespace


mode = "train"
dist = False
size = 224
logdir = "runs/wfdmamba/tiny_cifar100"

data = Namespace(
    type="DefaultCLS",
    loader_type="pil",
    root="/home/kaiser/dl_project/data/cifar100",
    nb_classes=100,
    train_transforms=[dict(type="Resize", size=(size, size)), dict(type="ToTensor")],
    test_transforms=[dict(type="Resize", size=(size, size)), dict(type="ToTensor")],
)

model = Namespace(name="WFDMamba", model_kwargs=dict(stage_depths=(1, 2, 1)))
optim = Namespace(lr=0.001, weight_decay=0.01)

trainer = Namespace(
    name="CLSTrainer",
    device="cuda:0",
    epochs=100,
    train_batches=None,
    val_batches=None,
    data=Namespace(
        batch_size_per_gpu=4,
        batch_size_per_gpu_test=4,
        num_workers_per_gpu=0,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    ),
)
