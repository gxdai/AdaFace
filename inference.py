import net
import torch
import os
from face_alignment import align
import numpy as np
import pickle

adaface_models = {
    'ir_50':"pretrained/adaface_ir50_ms1mv2.ckpt",
}

def load_pretrained_model(architecture='ir_50'):
    # load model and pretrained statedict
    assert architecture in adaface_models.keys()
    model = net.build_model(architecture)
    statedict = torch.load(adaface_models[architecture])['state_dict']
    model_statedict = {key[6:]:val for key, val in statedict.items() if key.startswith('model.')}
    model.load_state_dict(model_statedict)
    model.eval()
    return model

def to_input(pil_rgb_image):
    images = []
    for img in pil_rgb_image:
        np_img = np.array(img)
        brg_img = ((np_img[:,:,::-1] / 255.) - 0.5) / 0.5
        tensor = torch.tensor([brg_img.transpose(2,0,1)]).float()
        images.append(tensor)
    return torch.concat(images, dim=0)

if __name__ == '__main__':

    model = load_pretrained_model('ir_50')
    feature, norm = model(torch.randn(2,3,112,112))

    test_image_path = 'friends_images'
    features = []
    database = dict()
    for fname in sorted(os.listdir(test_image_path)):
        character, ext = os.path.splitext(fname)
        path = os.path.join(test_image_path, fname)
        aligned_rgb_img = align.get_aligned_face(path)
        assert len(aligned_rgb_img) == 1
        aligned_rgb_img[0].save(os.path.join(test_image_path, character + "_crop" + ".png"))
        bgr_tensor_input = to_input(aligned_rgb_img)
        feature, _ = model(bgr_tensor_input)
        # import pdb; pdb.set_trace()
        features.append(feature)
        database[character] = feature

    with open("fridends.pkl", "wb") as fout:
        pickle.dump(database, fout)
    similarity_scores = torch.cat(features) @ torch.cat(features).T
    print(similarity_scores)
    

