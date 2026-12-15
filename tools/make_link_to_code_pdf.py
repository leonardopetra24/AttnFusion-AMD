#!/usr/bin/env python3
"""Create the IEEE LATAMT Link-to-Code PDF only after the real GitHub URL exists.
Requires: pip install reportlab
Example: python tools/make_link_to_code_pdf.py --url https://github.com/OWNER/REPO
"""
import argparse
from pathlib import Path
from urllib.parse import urlparse
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit

parser=argparse.ArgumentParser()
parser.add_argument('--url',required=True,help='Real and published GitHub repository URL (https://github.com/owner/repo)')
parser.add_argument('--out',default='Link_to_Code_AttnFusion_AMD_ID11215.pdf')
args=parser.parse_args()
u=urlparse(args.url)
if u.scheme!='https' or u.hostname!='github.com' or len(u.path.strip('/').split('/'))<2 or '<' in args.url or '>' in args.url:
    raise SystemExit('ERROR: Provide a real https://github.com/OWNER/REPOSITORY link. No placeholders.')
filename=Path(args.out);c=canvas.Canvas(str(filename),pagesize=A4)
W,H=A4; margin=50;y=H-65
c.setFont('Helvetica-Bold',17);c.drawString(margin,y,'LINK TO CODE - IEEE LATIN AMERICA TRANSACTIONS');y-=29
c.setFont('Helvetica',11);c.drawString(margin,y,'Submission ID: 11215');y-=32
c.setFont('Helvetica-Bold',12);c.drawString(margin,y,'Paper title');y-=20
c.setFont('Helvetica',10)
for line in simpleSplit('AttnFusion-AMD: Bidirectional Cross-Guided ConvNeXt-EfficientNet Fusion for Multiclass Ocular Disease Classification From Fundus Images','Helvetica',10,W-2*margin):
    c.drawString(margin,y,line);y-=16
y-=20
c.setFont('Helvetica-Bold',12);c.drawString(margin,y,'GitHub code repository');y-=22
c.setFillColor(colors.HexColor('#0d47a1'));c.setFont('Helvetica-Bold',10)
for line in simpleSplit(args.url,'Helvetica-Bold',10,W-2*margin):
    c.drawString(margin,y,line);c.linkURL(args.url,(margin,y-4,W-margin,y+12),relative=0);y-=16
c.setFillColor(colors.black);y-=18
c.setFont('Helvetica',10)
for line in simpleSplit('Reproducibility scope: primary held-out prediction-to-statistics calculations and secondary published discordance-count arithmetic checks. The current repository does not reproduce end-to-end training from raw images unless its contents have since been extended and verified.', 'Helvetica',10,W-2*margin):
    c.drawString(margin,y,line);y-=15
c.setFont('Helvetica-Oblique',9);y-=20
c.drawString(margin,y,'Prepared by the authors. Test the URL in a logged-out browser before upload to OJS.')
c.save();print(filename.resolve())
