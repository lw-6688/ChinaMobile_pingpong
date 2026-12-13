"""Train a table object detector on official pingpong annotations with disjoint sources."""
from pathlib import Path
import os,shutil,time,json,hashlib
os.environ['YOLO_AUTOINSTALL']='false';os.environ['WANDB_DISABLED']='true';os.environ['COMET_MODE']='DISABLED'
import torch
from ultralytics import YOLO,settings
from ultralytics.utils import WEIGHTS_DIR

def main():
    torch.set_num_threads(4);assert torch.cuda.is_available()
    root=Path('/participant/codex_pp/train_table_detector_v1');root.mkdir(exist_ok=True)
    source=Path('/participant/codex_bb/train_player_v1/yolo26n.pt')
    cache=WEIGHTS_DIR/'yolo26n.pt';cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists() or cache.stat().st_size==0:shutil.copy2(source,cache)
    for key in ['wandb','comet','clearml','mlflow','neptune','raytune','tensorboard','hub']:
        if key in settings:settings.update({key:False})
    deadline=time.monotonic()+12*60
    model=YOLO(str(source))
    def save(trainer):
        print('TABLE_CHECKPOINT',trainer.epoch+1,'CUDA_MAX_MB',round(torch.cuda.max_memory_allocated()/1024**2),flush=True)
        if time.monotonic()>deadline:trainer.stop=True
    model.add_callback('on_model_save',save)
    model.train(data='/participant/codex_pp/table_detector_data/dataset.yaml',epochs=6,imgsz=640,batch=8,device=0,
                workers=4,optimizer='AdamW',lr0=.001,lrf=.1,weight_decay=.0005,warmup_epochs=1,
                mosaic=.2,close_mosaic=2,mixup=0,copy_paste=0,scale=.25,translate=.05,hsv_h=.015,
                hsv_s=.35,hsv_v=.2,fliplr=.5,flipud=0,degrees=0,
                project=str(root/'runs'),name='table_v1',exist_ok=True,save_period=1,plots=False,
                verbose=False,amp=True,seed=2026,deterministic=True,patience=4,cache=False)
    best=root/'runs/table_v1/weights/best.pt';m=YOLO(str(best))
    exported=m.export(format='onnx',imgsz=640,batch=1,opset=13,device='cpu',simplify=False,dynamic=False,half=False,nms=False)
    dst=root/'table.onnx';shutil.copy2(exported,dst)
    import onnx
    graph=onnx.load(str(dst));shape=[d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
    assert shape==[1,300,6]
    info={'official_training_only':True,'public_used_for_training':False,'train_source_groups_disjoint_from_validation':True,
          'input':[1,3,640,640],'output':shape,'pretrained':'COCO YOLO26n, same family as supplied reference',
          'pretrained_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'onnx_sha256':hashlib.sha256(dst.read_bytes()).hexdigest()}
    (root/'provenance.json').write_text(json.dumps(info,indent=2));print('TABLE_DETECTOR_EXPORT_OK',str(dst),flush=True)

if __name__=='__main__':main()
