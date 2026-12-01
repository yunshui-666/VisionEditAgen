import numpy as np
from PIL import Image, ImageDraw

DEMO_INSTRUCTION = "将沙发改成深蓝色，删除桌上的杯子，在窗边添加一盆绿植，保持其他区域不变。"
SOFA = (190, 111, 73)
BLUE = (32, 62, 115)
CUP = (224, 74, 71)
LEAF = (53, 113, 70)
WINDOW = (172, 204, 209)
POT = (149, 81, 58)


def demo_room() -> np.ndarray:
    """CPU-generated scene with exact color labels for the simulated provider."""
    image = Image.new("RGB", (960, 640), (227, 218, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 372, 959, 639), fill=(184, 155, 129))
    draw.rectangle((0, 353, 959, 371), fill=(238, 226, 211))
    draw.rounded_rectangle((650, 61, 897, 322), 10, fill=(247, 244, 229))
    draw.rectangle((666, 77, 882, 305), fill=WINDOW)
    draw.line((772, 77, 772, 305), (247, 244, 229), 8)
    draw.line((666, 193, 882, 193), (247, 244, 229), 8)
    draw.rectangle((636, 314, 910, 326), fill=(243, 235, 214))
    draw.rounded_rectangle((155, 88, 345, 255), 6, fill=(116, 83, 64))
    draw.rectangle((165, 98, 335, 245), fill=(246, 233, 199))
    draw.ellipse((210, 133, 290, 213), fill=(208, 145, 87))
    draw.ellipse((77, 484, 743, 611), fill=(207, 186, 156))
    draw.rounded_rectangle((130, 307, 537, 506), 42, fill=SOFA)
    draw.rounded_rectangle((107, 382, 562, 512), 30, fill=SOFA)
    draw.line((173, 435, 494, 435), fill=(129, 74, 53), width=5)
    draw.line((328, 323, 328, 431), fill=(129, 74, 53), width=4)
    draw.rectangle((143, 507, 171, 521), fill=(78, 59, 49))
    draw.rectangle((501, 507, 529, 521), fill=(78, 59, 49))
    draw.ellipse((418, 443, 746, 527), fill=(115, 83, 68))
    draw.ellipse((418, 431, 746, 503), fill=(154, 116, 88))
    draw.line((468, 499, 459, 554), fill=(103, 75, 62), width=11)
    draw.line((687, 497, 695, 550), fill=(103, 75, 62), width=11)
    draw.rounded_rectangle((554, 422, 588, 459), 7, fill=CUP)
    draw.ellipse((584, 429, 601, 447), outline=CUP, width=5)
    return np.asarray(image)
