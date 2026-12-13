"""Reject a strong horizontal acceleration beyond a corroborated tabletop edge."""
from .landing_events import PARAMS


def outside_sides(event, box):
    x0,y0,x1,y1 = box
    return {i for i, outside in enumerate((event.x < x0, event.y < y0, event.x > x1, event.y > y1)) if outside}


def consistency(a, b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap/union if union > 0 else 0


def suppress_paddle_hits(events, trajectory, boxes, width, noise):
    by_frame = {int(f):(x,y) for f,x,y,c in trajectory if c >= PARAMS['min_confidence']}
    scale = width/1920
    result = []
    for event in events:
        frame = event.frame_id
        reject = False
        if all(f in by_frame for f in range(frame-1,frame+2)):
            a,b,c = (by_frame[f] for f in range(frame-1,frame+2))
            incoming_x, outgoing_x = b[0]-a[0], c[0]-b[0]
            impulse_x = abs(outgoing_x-incoming_x)
            if (abs(outgoing_x) > 2*abs(incoming_x) + noise*scale
                    and abs(outgoing_x) > abs(c[1]-b[1])
                    and impulse_x >= PARAMS['min_velocity_drop']*scale):
                near = sorted((item for item in boxes if item[1] is not None and abs(item[0]-frame)<=23),
                              key=lambda item: abs(item[0]-frame))
                if len(near)>=2 and abs(near[0][0]-frame)<=10:
                    main, secondary = near[0][1], near[1][1]
                    reject = consistency(main,secondary) >= .85 and bool(outside_sides(event,main) & outside_sides(event,secondary))
        if not reject:
            result.append(event)
    return result
