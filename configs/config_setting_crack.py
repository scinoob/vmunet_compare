from torchvision import transforms
from utils import *

from datetime import datetime

class setting_config:
    """
    Config for crack segmentation datasets: crack500, cfd, mcd
    All are binary segmentation tasks (crack vs. background)
    """

    network = 'vmunet'
    model_config = {
        'num_classes': 1,  # Binary segmentation
        'input_channels': 3,
        # ----- VM-UNet ----- #
        'depths': [2, 2, 2, 2],
        'depths_decoder': [2, 2, 2, 1],
        'drop_path_rate': 0.2,
        'load_ckpt_path': './pre_trained_weights/vmamba_small_e238_ema.pth',
    }

    # Supported crack datasets: 'crack500', 'cfd', 'mcd'
    datasets = 'cfd'
    
    if datasets == 'crack500':
        # Crack500: 320x640 images
        # Structure: train/image/, train/mask/, test/image/, test/mask/, validation/image/, validation/mask/
        data_path = '../data/crack500/'
        input_size_h = 320  # Original height
        input_size_w = 640  # Original width (can be resized to square if needed)
        # Alternative: resize to 256x256 or 320x320 for uniform processing
        input_size_h = 320
        input_size_w = 320
    elif datasets == 'cfd':
        # CFD: 320x480 images
        # Structure: train/image/, train/groundtruth/, validation/image/, validation/groundtruth/, test/image/, test/groundtruth/
        # Note: CFD has special naming conventions
        data_path = '../data/CFD/'
        input_size_h = 320  # Original height
        input_size_w = 480  # Original width
        # Alternative: resize to 320x320
        input_size_h = 320
        input_size_w = 320
    elif datasets == 'mcd':
        # MCD dataset path (structure similar to crack datasets)
        data_path = '../data/MCD/'
        input_size_h = 256
        input_size_w = 256
    else:
        raise Exception('Dataset is not supported! Supported: crack500, cfd, mcd')

    # Loss function - BCE + Dice for binary segmentation
    criterion = BceDiceLoss(wb=1, wd=1)

    pretrained_path = './pre_trained/'
    num_classes = 1
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 4  # Can be increased for crack datasets
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    batch_size = 16  # Adjust based on GPU memory
    epochs = 300

    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    print_interval = 20
    val_interval = 10  # More frequent validation for crack datasets
    save_interval = 100
    threshold = 0.5
    # 启动测试和保存图像，貌似默认就是会启动测试和保存图像，没必要改动
    only_test_and_save_figs = False
    best_ckpt_path = './results/vmunet_crack500_Thursday_05_March_2026_11h_46m_42s/checkpoints/best-epoch274-loss0.3441.pth'
    img_save_path = 'PATH_TO_SAVE_IMAGES'

    # Data augmentation for crack detection
    train_transformer = transforms.Compose([
        myNormalize(datasets, train=True),
        myToTensor(),
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myResize(input_size_h, input_size_w)
    ])
    test_transformer = transforms.Compose([
        myNormalize(datasets, train=False),
        myToTensor(),
        myResize(input_size_h, input_size_w)
    ])

    # Optimizer settings (AdamW recommended)
    opt = 'AdamW'
    assert opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'
    if opt == 'Adadelta':
        lr = 0.01
        rho = 0.9
        eps = 1e-6
        weight_decay = 0.05
    elif opt == 'Adagrad':
        lr = 0.01
        lr_decay = 0
        eps = 1e-10
        weight_decay = 0.05
    elif opt == 'Adam':
        lr = 0.001
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 0.0001
        amsgrad = False
    elif opt == 'AdamW':
        lr = 0.001  # Learning rate for crack segmentation
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False
    elif opt == 'Adamax':
        lr = 2e-3
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 0
    elif opt == 'ASGD':
        lr = 0.01
        lambd = 1e-4
        alpha = 0.75
        t0 = 1e6
        weight_decay = 0
    elif opt == 'RMSprop':
        lr = 1e-2
        momentum = 0
        alpha = 0.99
        eps = 1e-8
        centered = False
        weight_decay = 0
    elif opt == 'Rprop':
        lr = 1e-2
        etas = (0.5, 1.2)
        step_sizes = (1e-6, 50)
    elif opt == 'SGD':
        lr = 0.01
        momentum = 0.9
        weight_decay = 0.05
        dampening = 0
        nesterov = False
    
    # Scheduler settings
    sch = 'CosineAnnealingLR'
    if sch == 'StepLR':
        step_size = epochs // 5
        gamma = 0.5
        last_epoch = -1
    elif sch == 'MultiStepLR':
        milestones = [60, 120, 150]
        gamma = 0.1
        last_epoch = -1
    elif sch == 'ExponentialLR':
        gamma = 0.99
        last_epoch = -1
    elif sch == 'CosineAnnealingLR':
        T_max = 50
        eta_min = 0.00001
        last_epoch = -1
    elif sch == 'ReduceLROnPlateau':
        mode = 'min'
        factor = 0.1
        patience = 10
        threshold = 0.0001
        threshold_mode = 'rel'
        cooldown = 0
        min_lr = 0
        eps = 1e-08
    elif sch == 'CosineAnnealingWarmRestarts':
        T_0 = 50
        T_mult = 2
        eta_min = 1e-6
        last_epoch = -1
    elif sch == 'WP_MultiStepLR':
        warm_up_epochs = 10
        gamma = 0.1
        milestones = [125, 225]
    elif sch == 'WP_CosineLR':
        warm_up_epochs = 20