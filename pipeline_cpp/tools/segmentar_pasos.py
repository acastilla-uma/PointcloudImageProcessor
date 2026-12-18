"""Visualiza las consultas del checkpoint Swin-S de RELLIS en una imagen RGB."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.swin_transformer import shifted_window_attention

from export_mask2former import PROJECT, class_table, verify
from mask_weights import Loader


def backbone(net, rgb):
    patch = net.patch_embed
    x = patch.norm(patch.projection(rgb).permute(0, 2, 3, 1))
    outputs = []
    for level, stage in enumerate(net.stages):
        for block in stage.blocks:
            attention = block.attn.w_msa
            window = block.attn.window_size
            shift = block.attn.shift_size
            bias = attention.relative_position_bias_table[attention.relative_position_index.reshape(-1)]
            bias = bias.reshape(window**2, window**2, -1).permute(2, 0, 1)[None]
            x = x + shifted_window_attention(
                block.norm1(x), attention.qkv.weight, attention.proj.weight, bias,
                [window, window], attention.num_heads, [shift, shift],
                qkv_bias=attention.qkv.bias, proj_bias=attention.proj.bias, training=False)
            x = x + block.ffn.layers(block.norm2(x))
        outputs.append(getattr(net, f'norm{level}')(x).permute(0, 3, 1, 2))
        if stage.downsample is not None:
            merge = stage.downsample
            _, h, w, _ = x.shape
            patches = merge.sampler(x.permute(0, 3, 1, 2)).transpose(1, 2)
            x = merge.reduction(merge.norm(patches)).reshape(1, h//2, w//2, -1)
    return outputs


def positions(module, h, w):
    y, x = torch.meshgrid(torch.arange(1,h+1), torch.arange(1,w+1), indexing='ij')
    frequencies = module.temperature ** (2*(torch.arange(module.num_feats)//2)/module.num_feats)
    vectors = []
    for grid, size in [(y,h),(x,w)]:
        phase = ((grid + module.offset)/(size+module.eps)*module.scale)[...,None]/frequencies
        vectors.append(torch.stack((phase[...,0::2].sin(),phase[...,1::2].cos()),-1).flatten(-2))
    return torch.cat(vectors,-1).reshape(1,h*w,-1)


def flatten(x):
    return x.flatten(2).transpose(1,2)


def deform(att, value, query, refs, shapes):
    length = value.shape[1]
    heads, levels, points = att.num_heads, att.num_levels, att.num_points
    offsets = att.sampling_offsets(query).reshape(length,heads,levels,points,2)
    weights = att.attention_weights(query).reshape(length,heads,levels*points).softmax(-1)
    weights = weights.reshape(length,heads,levels,points)
    chunks = att.value_proj(value).split([h*w for h,w in shapes],dim=1)
    result = 0
    for i, ((h,w), chunk) in enumerate(zip(shapes,chunks)):
        grid = refs[:,None,None,:] + offsets[:,:,i]/torch.tensor([w,h])
        feature = chunk.reshape(h,w,heads,-1).permute(2,3,0,1)
        sampled = F.grid_sample(feature,grid.permute(1,0,2,3)*2-1,align_corners=False)
        result = result + (sampled.permute(2,0,3,1)*weights[:,:,i,:,None]).sum(2)
    return att.output_proj(result.reshape(1,length,-1))


def pixel_decoder(net, features):
    maps = [c.gn(c.conv(f)) for c,f in zip(net.input_convs,reversed(features))]
    shapes = [m.shape[-2:] for m in maps]
    refs, codes = [], []
    for i,(h,w) in enumerate(shapes):
        y,x = torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
        refs.append(torch.stack(((x+.5)/w,(y+.5)/h),-1).reshape(-1,2))
        codes.append(positions(net.postional_encoding,h,w)+net.level_encoding.weight[i])
    pos = torch.cat(codes,1)
    refs = torch.cat(refs)
    value = torch.cat([flatten(m) for m in maps],1)
    for layer in net.encoder.layers:
        value = layer.norms[0](value+deform(layer.self_attn,value,value+pos,refs,shapes))
        value = layer.norms[1](value+layer.ffn.layers(value))
    maps = [chunk.transpose(1,2).reshape_as(m) for chunk,m in
            zip(value.split([h*w for h,w in shapes],1),maps)]
    lateral, output = net.lateral_convs[0], net.output_convs[0]
    fine = lateral.gn(lateral.conv(features[0]))
    fine = fine + F.interpolate(maps[-1],size=fine.shape[-2:],mode='bilinear',align_corners=False)
    return maps, net.mask_feature(output.activate(output.gn(output.conv(fine))))


def predict(net, image):
    rgb = torch.from_numpy(np.array(image)).permute(2,0,1)[None].float()
    prep = net.data_preprocessor
    rgb = F.interpolate(rgb,(640,1024),mode='bilinear',align_corners=False)
    mean = prep.mean if prep is not None else torch.tensor([123.675,116.28,103.53])[:,None,None]
    std = prep.std if prep is not None else torch.tensor([58.395,57.12,57.375])[:,None,None]
    features = backbone(net.backbone,(rgb-mean)/std)
    head = net.decode_head
    maps, pixels = pixel_decoder(head.pixel_decoder,features)
    q = head.query_feat.weight[:,None,:]
    qp = head.query_embed.weight[:,None,:]
    history = []
    for i in range(len(head.transformer_decoder.layers)+1):
        norm = head.transformer_decoder.post_norm(q[:,0])
        classes = head.cls_embed(norm).softmax(-1)[:,:-1]
        masks = torch.einsum('qc,bchw->bqhw',head.mask_embed(norm),pixels)
        history.append(masks[0])
        if i == len(head.transformer_decoder.layers):
            break
        level = i % len(maps)
        m = maps[level]
        layer = head.transformer_decoder.layers[i]
        key = flatten(head.decoder_input_projs[level](m)).transpose(0,1)+head.level_embed.weight[level]
        pos = positions(head.decoder_positional_encoding,*m.shape[-2:]).transpose(0,1)
        gate = F.interpolate(masks,m.shape[-2:],mode='bilinear',align_corners=False)[0].flatten(1)<0
        gate[gate.all(1)] = False
        cross = layer.cross_attn.attn
        q = layer.norms[0](q+cross(q+qp,key+pos,key,attn_mask=gate,need_weights=True)[0])
        q = layer.norms[1](q+layer.self_attn.attn(q+qp,q+qp,q,need_weights=True)[0])
        q = layer.norms[2](q+layer.ffn.layers(q))
    # MMSeg resizes mask logits before sigmoid and class aggregation.
    full = F.interpolate(masks,(640,1024),mode='bilinear',align_corners=False)[0].sigmoid()
    scores = torch.einsum('qc,qhw->chw',classes,full)
    if not torch.isfinite(scores).all():
        raise ValueError('Puntuaciones no finitas en el decodificador')
    labels = F.interpolate(scores[None],image.size[::-1],mode='bilinear',align_corners=False)[0].argmax(0)
    query = int((classes.max(1).values*full.mean((1,2))).argmax())
    return history,query,labels,classes.shape[1],features[0].square().mean(1)[0].sqrt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagen',type=Path)
    parser.add_argument('salida',type=Path)
    parser.add_argument('--ontology',type=Path)
    args = parser.parse_args()
    weight = PROJECT/'runtime/mask2former_swin_s_official.pt'
    verify(weight)
    net = torch.load(weight,map_location='cpu',pickle_module=Loader).eval()
    torch.set_num_threads(4)
    image = Image.open(args.imagen).convert('RGB')
    with torch.inference_mode():
        history,q,labels,count,activation = predict(net,image)
    rows = class_table(net,count,args.ontology).splitlines()
    colors = np.array([list(map(int,r.split('\t')[0].split())) for r in rows],dtype='uint8')
    args.salida.mkdir(parents=True,exist_ok=True)
    view = image.copy()
    view.thumbnail((900,520))
    font = ImageFont.truetype('arial.ttf',20)
    frames = []
    def panel(img,title,caption):
        canvas = Image.new('RGB',(960,628),'#152431')
        canvas.paste(img,((960-img.width)//2,55))
        draw = ImageDraw.Draw(canvas)
        draw.text((22,15),title,font=font,fill='white')
        draw.text((22,575),caption,font=font,fill='white')
        canvas.save(args.salida/f'paso_{len(frames)+1:02}.png')
        frames.append(canvas)
    panel(view,'Imagen RGB de entrada','La cámara registra esta escena. El modelo procesa la imagen a 1024 × 640.')
    low,high = torch.quantile(activation.flatten(),torch.tensor([.02,.98]))
    strength = ((activation-low)/(high-low).clamp_min(1e-8)).clamp(0,1)
    heat = Image.fromarray((255*strength).byte().numpy()).resize(view.size,Image.Resampling.BILINEAR)
    panel(heat.convert('RGB'),'Características visuales · primera escala de Swin',
          'Más claro = mayor magnitud de activación. Los tonos resumen los canales de esta escala.')
    for i in [0,len(history)//2,len(history)-1]:
        prob = Image.fromarray((history[i][q].sigmoid()*255).byte().numpy()).resize(view.size,Image.Resampling.BILINEAR)
        tinted = Image.blend(view,Image.new('RGB',view.size,'#ff3344'),.72)
        panel(Image.composite(tinted,view,prob),f'Consulta {q} · tras {i} capas del decodificador',
              'El rojo indica cuánto pertenece cada zona a esta propuesta de región.')
    ids = labels.byte().numpy()
    Image.fromarray(ids).save(args.salida/'ids.png')
    mask = Image.fromarray(colors[ids]).resize(view.size,Image.Resampling.NEAREST)
    panel(Image.blend(view,mask,.64),'Segmentación final · combinación de todas las consultas',
          'Cada color corresponde a la clase con mayor puntuación en ese píxel.')
    legend = Image.new('RGB',(960,52*((count+3)//4)),'#152431')
    draw = ImageDraw.Draw(legend)
    for i,row in enumerate(rows):
        x,y = i%4*240+10,i//4*52+12
        draw.rectangle((x,y,x+22,y+22),fill=tuple(colors[i]))
        draw.text((x+30,y),row.split('\t')[1],font=font,fill='white')
    legend.save(args.salida/'leyenda.png')
    frames[0].save(args.salida/'segmentacion.gif',save_all=True,append_images=frames[1:],duration=1900,loop=0)


if __name__ == '__main__':
    main()



