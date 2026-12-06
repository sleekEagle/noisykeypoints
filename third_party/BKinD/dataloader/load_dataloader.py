from __future__ import print_function, absolute_import

import os
import torchvision.transforms as transforms

from dataloader import h36m_dataset as h36m
from dataloader import mouse_dataset as mouse
from dataloader import custom_dataset 

from dataloader import data_utils

def load_dataloader(args):

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    loader = data_utils.box_loader if args.bounding_box else data_utils.default_loader

    if args.dataset == 'H36M':
        traindir = os.path.join(args.data)
        valdir = os.path.join(args.data)

        train_dataset = h36m.H36MDataset(traindir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, frame_gap=args.frame_gap, crop_box=args.bounding_box)

        val_dataset = h36m.H36MDataset(valdir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, frame_gap=args.frame_gap, crop_box=args.bounding_box)

    elif args.dataset == 'CalMS21':
        traindir = os.path.join(args.data)
        valdir = os.path.join(args.data)
        noise = getattr(args, 'noise', None)  # noisykeypoints: on-the-fly corruption (dataloader/noise.py)
        print('noise:', noise)
        motion_mask = getattr(args, 'motion_mask', None)  # noisykeypoints: dataloader/background.py
        print('motion mask:', motion_mask)
        tracks = getattr(args, 'tracks', None)  # noisykeypoints: dataloader/tracks.py (warp track loss)

        train_dataset = mouse.MouseDataset(traindir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, noise=noise, motion_mask=motion_mask, tracks=tracks,
                              temporal=getattr(args, 'temporal', None),  # noisykeypoints: k-frame means
                              input_frames=getattr(args, 'input_frames', None),  # noisykeypoints: frame stacks
                              clip_frames=getattr(args, 'clip_frames', None))  # noisykeypoints: blend tracker clips

        val_dataset = mouse.MouseDataset(valdir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, noise=noise, input_frames=getattr(args, 'input_frames', None))

    elif args.dataset == 'MPI3DHP':  # noisykeypoints: dataloader/mpi3dhp_dataset.py (128 px person-crop pairs)
        from dataloader import mpi3dhp_dataset
        noise = getattr(args, 'noise', None)
        print('noise:', noise)
        for opt in ('temporal', 'input_frames', 'tracks', 'clip_frames'):
            assert not getattr(args, opt, None), f'{opt} is not supported for MPI3DHP yet'
        tf = transforms.Compose([transforms.ToTensor(), normalize])  # crops are already image_size
        kw = dict(image_size=[args.image_size, args.image_size], noise=noise,
                  motion_mask=getattr(args, 'motion_mask', None))  # foreground penalty (mpi3dhp_dataset.py)
        train_dataset = mpi3dhp_dataset.MPI3DHPDataset(args.data, tf, tf, **kw)
        val_dataset = mpi3dhp_dataset.MPI3DHPDataset(args.data, tf, tf, subjects=(7, 8), **kw)

    elif args.dataset == 'EchoNet':  # noisykeypoints: dataloader/echo_dataset.py
        from dataloader import echo_dataset
        noise = getattr(args, 'noise', None)
        print('noise:', noise)
        for opt in ('temporal', 'input_frames'):
            assert not getattr(args, opt, None), f'{opt} is not supported for EchoNet yet'
        motion_mask = getattr(args, 'motion_mask', None)  # foreground for fg_penalty (echo_dataset.py)
        print('motion mask:', motion_mask)
        tf = transforms.Compose([transforms.ToTensor(), normalize])  # frames are already image_size
        kw = dict(image_size=[args.image_size, args.image_size], noise=noise,
                  frame_gap_s=float(getattr(args, 'frame_gap_s', 0.1)),
                  pair_stride=int(getattr(args, 'pair_stride', 10)))
        train_dataset = echo_dataset.EchoDataset(args.data, tf, tf, split='TRAIN', motion_mask=motion_mask,
                                                 tracks=getattr(args, 'tracks', None), **kw)
        val_dataset = echo_dataset.EchoDataset(args.data, tf, tf, split='VAL', **kw)

    elif args.dataset == 'custom_dataset':
        traindir = os.path.join(args.data, 'train')
        valdir = os.path.join(args.data, 'val')

        train_dataset = custom_dataset.CustomDataset(traindir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, frame_gap=args.frame_gap)

        val_dataset = custom_dataset.CustomDataset(valdir, transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              target_transform=transforms.Compose([
                              transforms.Resize(args.image_size),
                              transforms.CenterCrop(args.image_size),
                              transforms.ToTensor(),
                              normalize,]),
                              image_size=[args.image_size, args.image_size],
                              loader=loader, frame_gap=args.frame_gap)

    else:
        assert args.dataset in ["H36M", "CalMS21", "EchoNet", "custom_dataset"], \
        "Please write your own dataloader using custom_dataset.py and add your dataset name here"

    return train_dataset, val_dataset
