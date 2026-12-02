from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont
B=Path(__file__).resolve().parents[1]/'figures'
# Existing scientific curve panels, combined without changing the underlying plots.
ims=[Image.open(B/f'{c}_curve.png').convert('RGB') for c in ['2d','3d']]
can=Image.new('RGB',(2400,800),'white');draw=ImageDraw.Draw(can);font=ImageFont.truetype(findfont('DejaVu Sans'),42)
for i,im in enumerate(ims):
 im.thumbnail((1200,735));can.paste(im,(i*1200,65));draw.text((i*1200+70,8),['2D nnU-Net','3D nnU-Net'][i],fill='black',font=font)
can.save(B/'training_curves.png')
# A compact method flowchart; all stages are implemented, no new analysis branch implied.
f=Image.new('RGB',(1800,260),'white');d=ImageDraw.Draw(f);ft=ImageFont.truetype(findfont('DejaVu Sans'),27)
texts=['507 MRI + masks\n323 / 81 / 103 split','Preprocess\naligned images + labels','Train 2D and 3D\n1000 epochs each','Final checkpoints\nfull-volume prediction','Original-space\nDice / IoU / HD95']
for i,t in enumerate(texts):
 x=10+i*360;d.rectangle([x,25,x+320,150],outline='#526674',width=3);d.multiline_text((x+14,51),t,font=ft,fill='black',spacing=8)
 if i<4:d.line((x+322,87,x+353,87),fill='#526674',width=4);d.polygon([(x+353,87),(x+343,80),(x+343,94)],fill='#526674')
f.crop((0,0,1800,172)).save(B/'method_flow.png')
