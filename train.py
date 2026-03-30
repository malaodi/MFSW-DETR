import warnings, os
warnings.filterwarnings('ignore')
from ultralytics import RTDETR


if __name__ == '__main__':

    yaml = "MFSW-DETR.yaml"
    name = yaml.split('.')[0]
    # dataset = "AI-TOD.yaml"
    dataset = "VisDrone.yaml"
    batch = 4

    model = RTDETR('ultralytics/cfg/models/rt-detr/' + yaml)
    model.train(data='/home/malaodi/MFSW-DETR/ultralytics/cfg/datasets/'
                     + dataset,
                cache=False,
                imgsz=640,
                epochs=300,
                batch=batch,
                workers=8,
                project='runs/' + dataset.split('.')[0] + '/train/bs' + str(batch),
                name=name
                )