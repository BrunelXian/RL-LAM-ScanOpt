"""Small SVG drawing primitives. Text remains searchable; coordinates are in viewBox units."""
from xml.etree.ElementTree import Element, SubElement, tostring

def elem(parent, name, **attrs):
    return SubElement(parent, name, {key.replace("_","-"):str(v) for key,v in attrs.items()})
class Sheet:
    def __init__(self, cfg, slug, theme, height):
        self.p=cfg["themes"][theme]
        self.font=cfg["font"]
        self.title_font=cfg["title_font"]
        self.root=Element("svg", {"xmlns":"http://www.w3.org/2000/svg","width":str(cfg["canvas_width"]),"height":str(height),"viewBox":f"0 0 {cfg['canvas_width']} {height}","role":"img","aria-labelledby":"title desc"})
        title, subtitle, desc=cfg["figures"][slug]
        elem(self.root,"title",id="title").text=title
        elem(self.root,"desc",id="desc").text=desc
        self.rect(0,0,cfg["canvas_width"],height,"paper")
        self.text(28,42,title,27,bold=True,heading=True)
        self.text(29,69,subtitle,16,"secondary")
    def color(self,k):
        return self.p.get(k,k)
    def text(self,x,y,t,size=16,color="ink",anchor="start",bold=False,heading=False):
        el=elem(self.root,"text",x=x,y=y,fill=self.color(color),font_family=self.title_font if heading else self.font,font_size=size,text_anchor=anchor,font_weight="600" if bold else "400")
        el.text=str(t)
    def rect(self,x,y,w,h,fill,stroke="none",sw=1):
        elem(self.root,"rect",x=x,y=y,width=w,height=h,fill=self.color(fill),stroke=self.color(stroke),stroke_width=sw)
    def path(self,d,color="ink",sw=1.6,fill="none",dash=None):
        attrs=dict(d=d,stroke=self.color(color),stroke_width=sw,fill=self.color(fill),stroke_linecap="round",stroke_linejoin="round")
        if dash:attrs["stroke_dasharray"]=dash
        elem(self.root,"path",**attrs)
    def line(self,x,y,X,Y,color="ink",sw=1.4,dash=None):
        self.path(f"M{x:.3f},{y:.3f} L{X:.3f},{Y:.3f}",color,sw,dash=dash)
    def circle(self,x,y,r,fill,stroke="none"):
        elem(self.root,"circle",cx=x,cy=y,r=r,fill=self.color(fill),stroke=self.color(stroke),stroke_width=1.4)
    def output(self):
        return '<?xml version="1.0" encoding="UTF-8"?>\n'+tostring(self.root,encoding="unicode")+"\n"

def qa_support(s,x,y,roll=False):
    s.path(f"M{x},{y} l-12,18 h24 z","ink",1.8,"pale")
    if roll:
        for dx in [-6,6]:s.circle(x+dx,y+22,2.4,"ink")
    by=y+(27 if roll else 21)
    s.line(x-17,by,x+17,by,"ink")
    for dx in [-11,-4,3,10]:s.line(x+dx,by,x+dx-4,by+5,"rule")
