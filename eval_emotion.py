import csv
import os
import re
import json
import argparse
from collections import defaultdict
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from minigpt4.common.config import Config
from minigpt4.common.eval_utils import prepare_texts, init_model, eval_parser, computeIoU
from minigpt4.conversation.conversation import CONV_VISION_minigptv2
from minigpt4.common.registry import registry
from minigpt4.datasets.datasets.first_face import FeatureFaceDataset
from minigpt4.models.attention_reallocation import *
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from minigpt4.datasets.data_utils import prepare_sample
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
def list_of_str(arg):
    return list(map(str, arg.split(',')))

parser = eval_parser()
parser.add_argument("--dataset", type=list_of_str, default='feature_face_caption', help="dataset to evaluate")
parser.add_argument("--res", type=float, default=100.0, help="resolution used in refcoco")
parser.add_argument("--resample", action='store_true', help="resolution used in refcoco")
args = parser.parse_args()

print("cfg:", args)
cfg = Config(args)


model, vis_processor = init_model(args)

model.eval()
CONV_VISION = CONV_VISION_minigptv2
conv_temp = CONV_VISION.copy()
conv_temp.system = ""

save_path = cfg.run_cfg.save_path

text_processor_cfg = cfg.datasets_cfg.feature_face_caption.text_processor.train
text_processor = registry.get_processor_class(text_processor_cfg.name).from_config(text_processor_cfg)
vis_processor_cfg = cfg.datasets_cfg.feature_face_caption.vis_processor.train
vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
error_records = []

print(args.dataset)
if 'feature_face_caption' in args.dataset:
    eval_file_path = cfg.evaluation_datasets_cfg["feature_face_caption"]["eval_file_path"]
    img_path = cfg.evaluation_datasets_cfg["feature_face_caption"]["img_path"]
    batch_size = cfg.evaluation_datasets_cfg["feature_face_caption"]["batch_size"]
    max_new_tokens = cfg.evaluation_datasets_cfg["feature_face_caption"]["max_new_tokens"]
    print(eval_file_path)
    print(img_path)
    print(batch_size)
    print(max_new_tokens)

    data = FeatureFaceDataset(vis_processor, text_processor, img_path, eval_file_path)
    # print(data)
    # print(data[0])
    eval_dataloader = DataLoader(data, batch_size=batch_size, shuffle=False)
    minigpt4_predict = []

    targets_list = []  
    answers_list = [] 
    names_list   = []
    for batch in eval_dataloader:
        images = batch['image']
        instruction_input = batch['instruction_input']
        targets = batch['answer']
        video_features = batch['video_features']

        
        texts = prepare_texts(instruction_input, conv_temp)
        answers,attention_scores = model.generate(images, video_features, texts, max_new_tokens=max_new_tokens, do_sample=False)

        
        for j in range(len(answers)):
            # print("raw answer:", answers[j])
            answers[j] = answers[j].split(" ")[-1]
            targets[j] = targets[j].split(" ")[-1]
            if answers[j] not in ['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise']:
            # if answers[j] not in ['neutral', 'angry', 'happy', 'sad', 'worried', 'surprise','fear','doubt','contempt']:
                print("Error: ", answers[j], " Target:", targets[j])
                answers[j] = 'neutral'
            if answers[j] != targets[j]:
                error_records.append({
                    'image_id': batch['image_id'][j],
                    'predicted': answers[j],
                    'target': targets[j]
                })
        targets_list.extend(targets)  
        answers_list.extend(answers)
        names_list.extend(batch['image_id'])

    accuracy = accuracy_score(targets_list, answers_list)
    precision = precision_score(targets_list, answers_list, average='weighted')
    recall = recall_score(targets_list, answers_list, average='weighted')
    f1 = f1_score(targets_list, answers_list, average='weighted')

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    cm = confusion_matrix(targets_list, answers_list)
    print(cm)
    if error_records:
        os.makedirs(save_path, exist_ok=True)
        
        json_path = os.path.join(save_path, 'incorrect_predictions.json')
        with open(json_path, 'w') as f:
            json.dump(error_records, f, indent=4)
        print(f"Saved incorrect predictions to {json_path}")
    else:
        print("All predictions are correct, nothing to save.")
