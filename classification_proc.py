from slideio import open_slide
import numpy as np
from skimage.color import rgb2hed
from datetime import datetime
from skimage.measure import regionprops_table

import torch
import torchvision
torchvision.disable_beta_transforms_warning()
import torchvision.transforms.v2 as transforms
from torchvision.models import resnet18

from skimage.color import rgb2hed

from cellpose.models import Cellpose

LYC_MODEL_PATH = '/home/ge49dah/torch_dataset/cell_models/lyc_color_augm_real_test_20251121_154325_79'
TUMOR_MODEL_PATH = '/home/ge49dah/torch_dataset/cell_models/tumor_color_augm_real_test_20251012_221045_150'
BATCH_SIZE = 2**11
MARGIN = 5
CROP_MARGIN_CENTER = 40


device = "cuda:2"


segmentation_model = Cellpose(model_type='cyto2', gpu=True)

classification_model = resnet18()
classification_model.conv1 = torch.nn.Conv2d(2,64,kernel_size=7,stride=2,padding=3,bias=False)
classification_model.fc = torch.nn.Linear(classification_model.fc.in_features, 2)

verbose = False

class HChannel(torch.nn.Module):
    def forward(self, img):
        return torch.tensor(np.moveaxis(rgb2hed(img)[:,:,0:2],-1,0), dtype=torch.float32)

transform_ops = transforms.Compose([
    transforms.ToImage(),
    transforms.ConvertImageDtype(),
    transforms.Resize((32,32), antialias=True),
    transforms.Normalize((0.5,), (0.5,))
])

transform_ops_1 = transforms.Compose([
    HChannel(),
    transforms.Resize((64,64), antialias=True),
    transforms.Normalize((0.5,), (0.5,))
])

def get_appropriate_tiles(scene, amount, size):
    """
    Generates tiles from slide that are adequate for classification.

    Parameters
    ----------
    scene : scene
        A slideio slide scene
    amount : int
        The amount of tiles to be retreived
    size : int
        The tile size in pixels

    Returns
    ----------
    A list of numpy image tiles
    """
    x_max, y_max = scene.size
    tile_coords = []
    tiles = []

    for i in range(amount * 2):
        if len(tile_coords) == amount:
            break
        rand_x,rand_y = np.random.randint(0, x_max - size), np.random.randint(0, y_max - size)
        # Check if there is already a tile in the selected area
        if any([x - size <= rand_x and rand_x <= x + size and y - size <= rand_y and rand_y <= y + size for x,y in tile_coords]):
            continue

        crop = scene.read_block((rand_x - MARGIN, rand_y - MARGIN, size + MARGIN, size + MARGIN))
        crop_h = rgb2hed(crop)[:,:,0]

        norm_hist = np.histogram(crop_h, bins=100)[0] / crop_h.size

        if np.std(norm_hist) < .045 and (np.sum(norm_hist[10:]) > .3 or np.sum(norm_hist[30:]) > .15):
            tile_coords.append((rand_x,rand_y))
            tiles.append(crop)

    print("Tried:", i)

    return tiles, tile_coords

def cell_coordinates(masks):
    """
    Iterator that outputs the bounding box coordinates of the segmentation masks.
    One step is equivalent to one tile being processed.

    Parameters
    ----------
    masks : NDarray
        Numpy array containing the segmentation masks

    Yields
    ----------
    A list of cell box coordinates segmented by the segmentation model in one tile
    """
    for mask in masks:
        mask = mask.astype(np.uint32)
        props = regionprops_table(mask, properties=('bbox',))
    
        minr = props['bbox-0']
        minc = props['bbox-1']
        maxr = props['bbox-2']
        maxc = props['bbox-3']

        crop_center_x = (minr + maxr) // 2
        crop_center_y = (minc + maxc) // 2

        valid = (
            (minr - MARGIN >= 0) &
            (maxr + MARGIN < mask.shape[0]) &
            (minc - MARGIN >= 0) &
            (maxc + MARGIN < mask.shape[1]) &
            (crop_center_x - CROP_MARGIN_CENTER >= 0) &
            (crop_center_x + CROP_MARGIN_CENTER < mask.shape[0]) &
            (crop_center_y - CROP_MARGIN_CENTER >= 0) &
            (crop_center_y + CROP_MARGIN_CENTER < mask.shape[1])
        )

        yield crop_center_x[valid], crop_center_y[valid]

def cell_ETL(state_dict_path, transformers, tiles, seg_size, is_lyc):
    """
    Extracts, Transforms, and Loads cell images for segmentation and classification results.

    Parameters
    ----------
    scene : scene
        The slideio slide scene from which to cut the cells from

    state_dict_path : str
        Path to the state dictionary of the classification model

    break_condition : function
        A function to determine if a break condition is fulfilled, controlling the loop's termination

    tiles : list
        The input tiles as list of (x,y) coordinates

    seg_size : int
        The segmentation size to apply for the cell segmentation model.

    Returns
    ----------
    break_condition_fulfilled : bool
        A boolean value indicating whether the break condition was fulfilled, determining the loop termination.
    """
    global classification_model

    
    print_v("{} Starting segmentation process...".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    masks = segmentation_model.eval(tiles, diameter=seg_size, channels=[[2,2]])[0]
    print_v("{} Starting classification process...".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))

    classification_model.load_state_dict(torch.load(state_dict_path))
    classification_model.eval()
    classification_model = classification_model.to(device)

    classification_set = []

    for tile, (coordinate_set_x, coordinate_set_y) in zip(tiles, cell_coordinates(masks)):
        detected_classes = [0,0]
        for j in range(0, len(coordinate_set_x), BATCH_SIZE):
            cell_imgs = []
            for k in range(j, j + BATCH_SIZE if j + BATCH_SIZE < len(coordinate_set_x) else len(coordinate_set_x)):
                x = coordinate_set_x[k]
                y = coordinate_set_y[k]

                crop = transformers(tile[x - CROP_MARGIN_CENTER : x + CROP_MARGIN_CENTER, y - CROP_MARGIN_CENTER : y + CROP_MARGIN_CENTER])

                cell_imgs.append(crop)

            cell_tensor = torch.stack(cell_imgs).to(device)

            outputs = classification_model(cell_tensor)

            if is_lyc:
                positives = len([arg for arg in outputs if torch.softmax(arg, dim=0)[0] > 0.9 and arg[0] > 1.5])
            else:
                positives = torch.sum(torch.argmax(outputs, dim=1) == 0).item()
            detected_classes[0] += positives
            detected_classes[1] += len(outputs) - positives
        classification_set.append(detected_classes)

    return classification_set

def classify(path, tile_amt, tile_size):
    adequate = False
    lesion = False

    scene = open_slide(path).get_scene(0)

    # Did we hit a lymph node?
    tiles, tile_coords = get_appropriate_tiles(scene, tile_amt, tile_size)
    classification_set_lyc = cell_ETL(LYC_MODEL_PATH, transform_ops_1, tiles, 28, True)

    # Tumor analysis
    classification_set_tumor = cell_ETL(TUMOR_MODEL_PATH, transform_ops_1, tiles, 55, False)

    return classification_set_lyc, classification_set_tumor, tile_coords

if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Processes svs files and tries to classify them.")
    parser.add_argument("filenumber", type=int, help="The file number to process")
    parser.add_argument("--tileno", type=int, default=50, help="The amount of tiles to analyse from the slide")
    parser.add_argument("--tilesize", type=int, default=500, help="The size of the tiles that should be analyses")
    parser.add_argument("-v", action="store_true")
    args = parser.parse_args()
    verbose = args.v

    classify('/media/research/viewer/data/projects/32/{}.svs'.format(args.filenumber), args.tileno, args.tilesize)
