"""Standalone source-face blur. Does not import ComfyUI-FeiHou-Easy-H3."""

from .blur import blur_faces, parse_face_blur


class H3FaceBlurAdapter:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE',),
            '模糊强度': (['自动', '关', '1档', '2档', '3档', '4档', '5档'],),
            '人脸检测模型': ('STRING', {'default': 'face_yolov8m.pt', 'multiline': False}),
        }}

    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('处理后画面',)
    FUNCTION = 'process'
    CATEGORY = 'H3 人物替换'

    def process(self, images, 模糊强度, 人脸检测模型):
        if 模糊强度 == '关':
            return (images,)
        setting = parse_face_blur(模糊强度)
        frames = images.detach().cpu() if hasattr(images, 'detach') else images
        result = blur_faces(frames, setting, detector=人脸检测模型.strip() or 'face_yolov8m.pt')
        if hasattr(images, 'device') and hasattr(result, 'to'):
            result = result.to(device=images.device, dtype=images.dtype)
        return (result,)


NODE_CLASS_MAPPINGS = {'H3FeiHouFaceBlurAdapter': H3FaceBlurAdapter}
NODE_DISPLAY_NAME_MAPPINGS = {'H3FeiHouFaceBlurAdapter': 'H3FaceBlurAdapter'}
