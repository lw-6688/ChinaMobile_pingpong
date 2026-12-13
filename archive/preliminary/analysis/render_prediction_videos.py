"""Render public-video predictions for visual inspection; never used at inference."""
from pathlib import Path
from collections import defaultdict
import json,cv2,numpy as np,subprocess,argparse
from PIL import Image,ImageDraw,ImageFont

parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['pingpang','basketball'],required=True)
parser.add_argument('--run',required=True);parser.add_argument('--output',required=True);parser.add_argument('--data');parser.add_argument('--presentation',action='store_true');parser.add_argument('--font');args=parser.parse_args()
root=Path(args.data) if args.data else Path('/participant')/args.task/'public_data';manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
status=json.loads((Path(args.run)/'run_status.json').read_text(encoding='utf-8')) if args.presentation else None
timings={row['video_id']:row for row in status['videos']} if status else {}
telemetry_path=Path(args.run)/'per_frame_timing.jsonl';realtime={}
if args.presentation and telemetry_path.exists():
 for line in telemetry_path.read_text(encoding='utf-8').splitlines():
  row=json.loads(line)
  if 'frame_id' in row:realtime[row['video_id'],int(row['frame_id'])]=float(row['rolling_processing_fps'])
pred=defaultdict(list)
for line in (Path(args.run)/'predictions.jsonl').read_text(encoding='utf-8').splitlines():
 if line.strip():
  row=json.loads(line);pred[row['video_id']].append(row)
output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
width,height,fps=1280,900 if args.presentation else 720,30
view_height=720;view_top=120 if args.presentation else 0
temp=output.with_suffix('.work.mp4');writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height));assert writer.isOpened()
for video in manifest['videos']:
 video_path=video.get('video_path',video.get('path',video.get('video','')))
 cap=cv2.VideoCapture(str(root/video_path));assert cap.isOpened()
 source_fps=cap.get(cv2.CAP_PROP_FPS);fid=0;events=pred[video['video_id']];by_frame=defaultdict(list)
 if args.presentation:
  timing=timings[video['video_id']]
  hud=Image.new('RGB',(width,height),(13,20,31));draw=ImageDraw.Draw(hud)
  font_path=args.font or next((p for p in ['C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if Path(p).is_file()),None)
  assert font_path,'Presentation requires a Chinese font; pass --font /path/to/font.ttf'
  font=lambda size:ImageFont.truetype(font_path,size)
  task_title='多视角乒乓球落点检测' if args.task=='pingpang' else '篮球球员检测与身份跟踪'
  draw.text((24,12),task_title,font=font(29),fill=(242,245,250))
  if not realtime:draw.text((24,57),f"本片段实测推理速度（平均）  {timing['fps']:.1f} FPS",font=font(29),fill=(77,225,195))
  draw.text((838,16),f"公开集整体  {status['performance']['infer_fps']:.1f} FPS",font=font(23),fill=(217,227,239))
  draw.text((838,58),'双卡同题并行 · GPU 实测' if realtime else '第七轮已验证版本 · GPU 实测',font=font(21),fill=(174,191,212))
  legend='黄色圆圈：预测触台落点（短暂保留以便观察）' if args.task=='pingpang' else '彩色框：预测球员位置；ID 为跟踪身份编号，不是球衣号码'
  draw.text((24,846),legend,font=font(20),fill=(238,240,245))
  draw.text((24,876),'动态FPS含解码与逐帧处理；整体FPS另计末尾融合/关联。画面按原片速度播放。' if realtime else 'FPS 来源：正式复测日志的片段均值；画面按原视频速度播放。',font=font(16),fill=(174,191,212))
  background=cv2.cvtColor(np.array(hud),cv2.COLOR_RGB2BGR)
  realtime_font=font(29)
 for row in events:by_frame[int(row['frame_id'])].append(row)
 while True:
  ok,frame=cap.read()
  if not ok:break
  h,w=frame.shape[:2];scale=min(width/w,view_height/h);nw,nh=round(w*scale),round(h*scale);ox,oy=(width-nw)//2,view_top+(view_height-nh)//2
  image=background.copy() if args.presentation else np.zeros((height,width,3),np.uint8);image[oy:oy+nh,ox:ox+nw]=cv2.resize(frame,(nw,nh))
  if realtime:
   value=realtime[video['video_id'],fid]
   patch=Image.new('RGB',(790,45),(13,20,31));ImageDraw.Draw(patch).text((0,0),f'实时处理速度（1秒窗口）  {value:.1f} FPS',font=realtime_font,fill=(77,225,195))
   image[57:102,24:814]=cv2.cvtColor(np.array(patch),cv2.COLOR_RGB2BGR)
  if args.task=='basketball':
   for row in by_frame[fid]:
    tid=int(row['track_id']);x1,y1,x2,y2=row['bbox'];color=tuple(int(x) for x in np.array([(tid*47)%180+60,(tid*83)%180+60,(tid*131)%180+60]))
    left,top=round(ox+x1*scale),round(oy+y1*scale);right,bottom=round(ox+x2*scale),round(oy+y2*scale)
    cv2.rectangle(image,(left,top),(right,bottom),color,2)
    label_y=max(view_top+22,top-5);cv2.rectangle(image,(left,label_y-22),(left+76,label_y+4),(12,16,22),-1)
    cv2.putText(image,'ID '+str(tid),(left+3,label_y),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
   label=f"BASKETBALL | clip {manifest['videos'].index(video)+1} | frame {fid} | predicted players {len(by_frame[fid])}"
  else:
   for row in events:
    age=fid-int(row['frame_id'])
    if 0<=age<12:
     x,y=round(ox+float(row['x'])*scale),round(oy+float(row['y'])*scale)
     cv2.circle(image,(x,y),10+age,(0,230,255),2);cv2.circle(image,(x,y),4,(0,230,255),-1)
     cv2.putText(image,'LANDING '+str(row['frame_id']),(max(0,x+12),max(26,y-12)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,230,255),2)
   angle=str(video.get('angle','')).replace('度','')
   label=f"PINGPONG | {angle} deg | {video['video_id']} | frame {fid} | landing predictions {len(events)}"
  if args.presentation:
   cv2.putText(image,label,(24,110),cv2.FONT_HERSHEY_DUPLEX,.52,(211,221,234),1)
  else:
   cv2.rectangle(image,(0,0),(width,42),(25,25,25),-1);cv2.putText(image,label,(15,29),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),2)
   cv2.putText(image,'Model predictions for visual review; not ground truth',(15,height-18),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
  # Resample to preserve each clip's native duration at the common output rate.
  rate=source_fps if source_fps>0 else fps
  for _ in range(round((fid+1)*fps/rate)-round(fid*fps/rate)):writer.write(image)
  fid+=1
 cap.release();print('VIDEO_RENDERED',args.task,video['video_id'],fid,flush=True)
writer.release()
subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(temp),'-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
temp.unlink()
probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,duration','-of','json',str(output)],text=True)
print('PREDICTION_VIDEO_READY',str(output),output.stat().st_size,probe,flush=True)
