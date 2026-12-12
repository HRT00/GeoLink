"""Render a 50-second research explainer from traceable, existing assets.

No generated predictions or synthetic performance measurements are used.
Run after prepare_assets.py. A silent MP4, chapter captions, and poster are saved.
"""
from pathlib import Path
import json
import math
import os

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/assets'
WORK = ROOT / '.demo-work'
W, H, FPS = 1280, 720, 24
BG, WHITE, MUTED, BLUE, TEAL, GOLD = '#0c1927', '#f4f7fa', '#a8becd', '#70b4ec', '#64cfbc', '#e2b366'
FONT_DIR = Path(os.environ.get('GEOLINK_FONT_DIR', 'C:/Windows/Fonts'))
REGULAR = os.environ.get('GEOLINK_FONT_REGULAR', str(FONT_DIR / 'arial.ttf'))
BOLD = os.environ.get('GEOLINK_FONT_BOLD', str(FONT_DIR / 'arialbd.ttf'))
FONTS = {}


def font(size, bold=False):
    key = size, bold
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(BOLD if bold else REGULAR, size)
    return FONTS[key]


def text(draw, xy, value, size=20, color=WHITE, bold=False, anchor=None):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def panel(image, path, box):
    item = Image.open(ASSETS / path).convert('RGB')
    width, height = box[2] - box[0], box[3] - box[1]
    item = item.resize((width, height), Image.Resampling.LANCZOS)
    image.paste(item, box[:2])


def box(draw, rect, label, color=BLUE, size=22):
    draw.rounded_rectangle(rect, radius=9, fill='#142b3d', outline=color, width=2)
    x, y = (rect[0]+rect[2])/2, (rect[1]+rect[3])/2
    lines = label.split('\n')
    for i, line in enumerate(lines):
        text(draw, (x, y + (i-(len(lines)-1)/2)*(size+7)), line, size, bold=True, anchor='mm')


def arrow(draw, start, end, color=MUTED, width=3):
    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1]-start[1], end[0]-start[0])
    tri = [end, (end[0]-12*math.cos(angle-.45),end[1]-12*math.sin(angle-.45)),
           (end[0]-12*math.cos(angle+.45),end[1]-12*math.sin(angle+.45))]
    draw.polygon(tri, fill=color)


def base(chapter, title, subtitle, source):
    image = Image.new('RGB', (W,H), BG)
    draw = ImageDraw.Draw(image)
    text(draw,(50,28),'GeoLink',24,bold=True)
    text(draw,(1230,35),f'{chapter+1:02d} / 05',14,MUTED,anchor='ra')
    draw.line((50,73,1230,73),fill='#294052',width=1)
    text(draw,(50,100),title,39,bold=True)
    text(draw,(50,157),subtitle,19,MUTED)
    text(draw,(50,667),source,12,MUTED)
    text(draw,(1230,667),'ACM MM 2026',12,MUTED,anchor='ra')
    return image


def main():
    raw=(ROOT/'docs/data.js').read_text(encoding='utf-8')
    data=json.loads(raw[raw.index('=')+1:].strip().removesuffix(';'))
    clouds=np.asarray(json.loads((ASSETS/'cloud-university.json').read_text()))[::2]
    templates=[]
    image=base(0,'Same place. Very different views.',
               'Viewpoint and weather change the visual evidence.',
               'Original image panels: Figure 5, arXiv:2604.13183v4. No online retrieval is run.')
    panel(image,'fog-rain-drone.webp',(95,235,445,585))
    panel(image,'fog-rain-satellite.webp',(835,235,1185,585))
    d=ImageDraw.Draw(image)
    text(d,(270,205),'DRONE · FOG + RAIN',14,BLUE,bold=True,anchor='ma')
    text(d,(1010,205),'SATELLITE',14,TEAL,bold=True,anchor='ma')
    text(d,(640,344),'ONE LOCATION',17,GOLD,bold=True,anchor='mm')
    text(d,(640,391),'A large view gap',24,bold=True,anchor='mm')
    arrow(d,(475,438),(805,438))
    text(d,(640,487),'Learn transferable structure.',17,MUTED,anchor='mm')
    templates.append(image)
    image=base(1,'A 3D anchor, used only in training.',
               'Reconstruct scene geometry from multi-view drone images.',
               'Real GeoLink-3D sample: University-1652 / 0839_group0. Display is centered and subsampled.')
    d=ImageDraw.Draw(image)
    text(d,(90,216),'RELEASED 3D SCENE',13,GOLD,bold=True)
    for rect,label in [((830,240,1210,315),'Offline VGGT reconstruction'),((830,365,1210,440),'Point-NN + multi-expert features'),((830,490,1210,565),'Guide 2D representation learning')]:
        box(d,rect,label,TEAL,19)
    arrow(d,(1020,318),(1020,355),TEAL); arrow(d,(1020,443),(1020,480),TEAL)
    templates.append(image)
    image=base(2,'One image pipeline at test time.',
               '3D training guidance transfers into the 2D image representations.',
               'Conceptual inference pipeline, based on Section 3.5. No simulated predictions or similarity scores.')
    d=ImageDraw.Draw(image)
    box(d,(55,260,255,340),'Query image',BLUE)
    box(d,(55,420,255,500),'Gallery images',TEAL)
    box(d,(355,305,590,455),'Shared image\nencoder +\naggregation',BLUE,22)
    box(d,(695,305,915,455),'Descriptor\nsimilarity',TEAL,23)
    box(d,(1020,305,1230,455),'Ranked\nlocations',GOLD,24)
    arrow(d,(255,300),(355,340),BLUE); arrow(d,(255,460),(355,420),TEAL)
    arrow(d,(590,380),(695,380)); arrow(d,(915,380),(1020,380))
    text(d,(640,555),'No point clouds are required at inference.',24,TEAL,bold=True,anchor='mm')
    templates.append(image)
    weather=[]
    for entry in data['cases']:
        image=base(3,'See the structure through the weather.',
                   entry['label']+' · University-1652 → SUES-200 @ 150 m',
                   'Original Figure 5 panels. PCA visualizations describe feature structure, not prediction confidence.')
        d=ImageDraw.Draw(image)
        for x,label,color in [(315,'INPUT',MUTED),(645,'CV-CITIES',MUTED),(975,'GEOLINK',TEAL)]:
            text(d,(x,207),label,14,color,bold=True,anchor='ma')
        for y,view in [(240,'drone'),(446,'satellite')]:
            text(d,(68,y+88),view.title(),17,MUTED)
            for x,kind in [(225,view),(555,'baseline-'+view),(885,'geolink-'+view)]:
                panel(image,Path(entry['panels'][kind]).name,(x,y,x+180,y+180))
        weather.append(image)
    templates.append(weather[0])
    image=base(4,'Generalization across unseen regions.',
               'Drone → Satellite · Recall@1 (%) · six train-to-test transfers',
               'Table 2, arXiv:2604.13183v4. Best baseline selected separately for each transfer; full axis is 0–100%.')
    d=ImageDraw.Draw(image)
    d.rectangle((750,201,770,214),fill='#91a9bb'); text(d,(780,197),'Best reported baseline',14,MUTED)
    d.rectangle((1040,201,1060,214),fill=TEAL); text(d,(1070,197),'GeoLink',14,TEAL)
    rows=data['protocols']['d2s']['rows']; ours=next(row for row in rows if row['name']=='GeoLink')
    stats=[]
    for i, domain in enumerate(data['protocols']['d2s']['domains']):
        value=ours['values'][i][0]
        prior=max(row['values'][i][0] for row in rows if row['name']!='GeoLink')
        stats.append((prior,value))
        text(d,(330,259+i*61),domain.replace('University-1652','U1652').replace('DenseUAV','DUAV').replace('SUES-200','SUES'),19,WHITE,anchor='ra')
    text(d,(390,628),'0',13,MUTED);text(d,(1150,628),'100%',13,MUTED,anchor='ra')
    templates.append(image)
    writer=imageio_ffmpeg.write_frames(str(ASSETS/'geolink-overview.mp4'),(W,H),fps=FPS,codec='libx264',
        pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=8,macro_block_size=16,
        output_params=['-movflags','+faststart','-crf','21','-preset','fast'])
    writer.send(None)
    try:
        for frame in range(50*FPS):
            t=frame/FPS; chapter=min(4,int(t//10)); local=t-chapter*10
            image=(weather[min(2,int(local/3.34))] if chapter==3 else templates[chapter]).copy()
            d=ImageDraw.Draw(image)
            if chapter==1:
                yaw=-.4+local*.16; pitch=.55
                cy,sy,cp,sp=math.cos(yaw),math.sin(yaw),math.cos(pitch),math.sin(pitch)
                x=clouds[:,0]*cy+clouds[:,2]*sy; z=-clouds[:,0]*sy+clouds[:,2]*cy
                y=clouds[:,1]*cp-z*sp; depth=clouds[:,1]*sp+z*cp
                for n in np.argsort(depth):
                    px,py=int(x[n]*270+400),int(y[n]*250+430)
                    if 60<px<760 and 240<py<635:
                        d.rectangle((px,py,px+2,py+2),fill=tuple(clouds[n,3:6].astype(int)))
            elif chapter==4:
                progress=min(1,local/1.7); progress=1-(1-progress)**3
                for i,(prior,value) in enumerate(stats):
                    y=250+i*61
                    d.line((390,y+14,1150,y+14),fill='#294052',width=1)
                    d.rectangle((390,y,390+7.6*prior*progress,y+10),fill='#91a9bb')
                    d.rectangle((390,y+16,390+7.6*value*progress,y+28),fill=TEAL)
                    text(d,(1170,y+8),f'{value:.2f}',18,TEAL,bold=True)
            for n in range(5):
                x=50+n*238
                d.rectangle((x,698,x+226,701),fill='#294052')
                fill=1 if n<chapter else (local/10 if n==chapter else 0)
                if fill: d.rectangle((x,698,x+226*fill,701),fill=TEAL if n==chapter else BLUE)
            if frame in [0,12*FPS,23*FPS,32*FPS,45*FPS]:
                image.save(WORK/f'film-check-{chapter}.jpg',quality=92)
            writer.send(image.tobytes())
            if frame%(10*FPS)==0: print(f'Rendered {frame//FPS}/50 seconds',flush=True)
    finally:
        writer.close()
    # High-contrast poster made from the same empirical image panels and cloud.
    poster=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(poster)
    text(d,(55,35),'GeoLink',25,bold=True); text(d,(1225,41),'ACM MULTIMEDIA 2026',13,MUTED,anchor='ra')
    text(d,(55,100),'Learn from geometry.',49,bold=True)
    text(d,(55,160),'Retrieve with images.',49,TEAL,bold=True)
    panel(poster,'fog-rain-drone.webp',(60,280,355,575)); panel(poster,'fog-rain-satellite.webp',(925,280,1220,575))
    d=ImageDraw.Draw(poster)
    text(d,(207,604),'DRONE',15,BLUE,bold=True,anchor='ma'); text(d,(1072,604),'SATELLITE',15,TEAL,bold=True,anchor='ma')
    for n in range(len(clouds)):
        x,y,z=clouds[n,:3]; px=int((x*.9+z*.3)*240+640); py=int((y*.6-z*.7)*220+440)
        if 380<px<900 and 270<py<580:d.rectangle((px,py,px+2,py+2),fill=tuple(clouds[n,3:6].astype(int)))
    text(d,(640,604),'3D TRAINING GUIDANCE',15,GOLD,bold=True,anchor='ma')
    text(d,(55,665),'50-second research overview · published figures & released 3D data',14,MUTED)
    poster.save(ASSETS/'film-poster.jpg',quality=94)
    captions=[
        'The same location looks different from a drone and a satellite. Viewpoint, occlusion, and weather complicate matching.',
        'GeoLink reconstructs scene point clouds with VGGT. Structural features guide representation learning during training.',
        'At inference, query and gallery images use a shared image encoder and aggregation module. Descriptors support retrieval without point clouds.',
        'Published PCA visualizations compare CV-Cities and GeoLink under fog-rain, fog-snow, and rain-snow. These are original Figure 5 panels.',
        'Across six cross-area transfers in Drone-to-Satellite retrieval, GeoLink has the highest Recall@1 in Table 2. Full results are available below.',
    ]
    vtt='WEBVTT\n\n'+ '\n\n'.join(f'{i+1}\n00:00:{i*10:02d}.000 --> 00:00:{(i+1)*10:02d}.000\n{caption}' for i,caption in enumerate(captions))+'\n'
    (ASSETS/'overview.vtt').write_text(vtt,encoding='utf-8')
    print('Saved',ASSETS/'geolink-overview.mp4',flush=True)


if __name__=='__main__':main()
