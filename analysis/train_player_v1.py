"""Fine-tune the same YOLO26n family on official player annotations only."""
from pathlib import Path
import os,time,json,hashlib
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['WANDB_DISABLED']='true'
os.environ['COMET_MODE']='DISABLED'
import torch
from ultralytics import YOLO,settings

def main():
    torch.set_num_threads(4);assert torch.cuda.is_available(),'No CUDA; no training started'
    for k in ['wandb','comet','clearml','mlflow','neptune','raytune','tensorboard','hub']:
        if k in settings:settings.update({k:False})
    root=Path('/participant/codex_bb/train_player_v1');root.mkdir(exist_ok=True)
    project=root/'runs';last=project/'player_v1/weights/last.pt'
    deadline=time.monotonic()+20*60
    def epoch_saved(trainer):
        print('PLAYER_CHECKPOINT_SAVED',trainer.epoch+1,'CUDA_MAX_MB',round(torch.cuda.max_memory_allocated()/1024**2),flush=True)
        if time.monotonic()>deadline:trainer.stop=True
    if last.exists():
        model=YOLO(str(last));model.add_callback('on_model_save',epoch_saved)
        model.train(resume=True,device=0)
    else:
        pretrained=root/'yolo26n.pt'
        model=YOLO(str(pretrained));model.add_callback('on_model_save',epoch_saved)
        provenance={'official_training_only':True,'public_used_for_training':False,'pretrained_family':'COCO YOLO26n, same family as supplied reference',
                    'pretrained_file':str(pretrained),'pretrained_sha256':hashlib.sha256(pretrained.read_bytes()).hexdigest(),
                    'training_tool_version':'8.4.131','base_environment_unchanged':True}
        (root/'provenance.json').write_text(json.dumps(provenance,indent=2))
        model.train(data='/participant/codex_bb/detector_data/dataset.yaml',epochs=6,imgsz=960,batch=8,device=0,
                    workers=4,optimizer='AdamW',lr0=.001,lrf=.1,weight_decay=.0005,warmup_epochs=1,
                    mosaic=.25,close_mosaic=2,mixup=0,copy_paste=0,scale=.25,translate=.05,
                    hsv_h=.015,hsv_s=.35,hsv_v=.2,fliplr=.5,flipud=0,degrees=0,
                    project=str(project),name='player_v1',exist_ok=True,save=True,save_period=1,
                    plots=False,verbose=False,amp=True,seed=2026,deterministic=True,patience=4,cache=False)
    best=project/'player_v1/weights/best.pt';assert best.exists()
    model=YOLO(str(best));onnx_path=model.export(format='onnx',imgsz=960,batch=1,opset=13,device='cpu',
                                             simplify=False,dynamic=False,half=False,nms=False)
    import onnx
    graph=onnx.load(onnx_path);shape=[d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
    assert shape==[1,300,6],shape
    target=root/'player_v1.onnx';target.write_bytes(Path(onnx_path).read_bytes())
    (root/'export.json').write_text(json.dumps({'onnx':str(target),'shape':shape,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},indent=2))
    print('PLAYER_EXPORT_OK',str(target),shape,flush=True)

if __name__=='__main__':main()
