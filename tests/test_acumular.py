import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from spf_tool.acumular import accumulate, select_pairs, sequence_signature


STAMP = 1581791678433744128


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_ply(path, colored=False):
    with path.open('rb') as stream:
        header = []
        while True:
            line = stream.readline().decode('ascii').strip()
            header.append(line)
            if line == 'end_header':
                break
        count = int(next(line for line in header if line.startswith('element vertex')).split()[-1])
        dtype = [('xyz','<f4',(3,)),('rgb','u1',(3,))] if colored else '<f4'
        values = np.frombuffer(stream.read(),dtype=dtype)
    if colored:
        assert len(values) == count
    else:
        values = values.reshape(-1,3)
        assert len(values) == count
    return values


class Predictor:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def predict(self,rgb,depth_input):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('synthetic inference failure')
        return (depth_input>0).astype('u1'),depth_input*2,None,{'test':True}


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.root = self.work/'sequence'
        self.root.mkdir()
        (self.root/'imagenes').mkdir()
        (self.root/'nubes').mkdir()
        (self.root/'imu.csv').write_text('tiempo_ns\n1\n')
        (self.root/'gps.csv').write_text('tiempo_ns\n1\n')
        (self.root/'resumen.json').write_text('{}')
        self.rows = []
        for i in range(2):
            stamp = STAMP+i*100000000
            image = f'imagenes/{stamp}.png'
            cloud = f'nubes/{stamp}.npy'
            Image.new('RGB',(1920,1200),(100+i,50,30)).save(self.root/image)
            points = np.zeros(4,dtype=[('x','<f4'),('y','<f4'),('z','<f4')])
            points['z'] = [10,12,0,float('nan')]
            points['x'] = [0,0.5,0,0]
            np.save(self.root/cloud,points)
            self.rows.append(dict(imagen=image,nube=cloud,tiempo_imagen_ns=str(stamp),tiempo_nube_ns=str(stamp),
                                  frame_lidar='ouster1/os1_lidar',frame_camara='pylon_camera'))
        write_csv(self.root/'correspondencias.csv',list(reversed(self.rows)))
        self.trajectory = self.work/'poses.csv'
        write_csv(self.trajectory,[dict(tiempo_ns=STAMP+i*100000000,tx=i*20,ty=0,tz=0,
                                     qx=0,qy=0,qz=0,qw=1) for i in range(2)])
        self.manifest = dict(status='complete',frame='map',pose_frame='lidar',timing='rigid-header',
                             input_directory=str(self.root.resolve()),
                             input_signature=sequence_signature(self.root),backend={'name':'fixture'})
        self.save_manifest()
        self.output = self.work/'result'
        self.calibration = patch('spf_tool.acumular.calibration',return_value=(np.eye(3),np.zeros(3)))
        self.calibration.start()
        self.addCleanup(self.calibration.stop)

    def save_manifest(self):
        self.trajectory.with_suffix('.json').write_text(json.dumps(self.manifest),encoding='utf-8')

    def run_accumulation(self,predictor=None):
        return accumulate(self.root,self.trajectory,self.output,predictor=predictor or Predictor())

    def test_binary_counts_colors_and_shared_final_pose(self):
        predictor = Predictor()
        report = self.run_accumulation(predictor)
        self.assertEqual(predictor.calls,2)
        self.assertEqual(report['puntos_originales'],4)
        self.assertEqual(report['puntos_filtrados'],4)
        self.assertEqual(report['puntos_diferencia'],8)
        original = read_ply(self.output/'original.ply')
        filtered = read_ply(self.output/'filtrada.ply')
        diff = read_ply(self.output/'diferencia.ply',True)
        np.testing.assert_allclose(original,[[0,0,10],[.5,0,12],[20,0,10],[20.5,0,12]])
        np.testing.assert_allclose(filtered,[[0,0,20],[1,0,24],[20,0,20],[21,0,24]],atol=1e-5)
        np.testing.assert_allclose(diff['xyz'][4:6],original[2:])
        np.testing.assert_allclose(diff['xyz'][6:8],filtered[2:])
        np.testing.assert_array_equal(diff['rgb'],[[255,0,0]]*2+[[0,255,0]]*2+[[255,0,0]]*2+[[0,255,0]]*2)
        self.assertEqual([r['tiempo_ns'] for r in report['capturas']],[STAMP,STAMP+100000000])
        self.assertTrue((self.output/'trayectoria.csv').is_file())
        self.assertEqual(report['timing'],'rigid-header')

    def test_select_unique_cloud_and_report_unmatched(self):
        duplicate = dict(self.rows[0],tiempo_imagen_ns=str(STAMP+1))
        unmatched = dict(self.rows[1],nube='',tiempo_nube_ns='')
        write_csv(self.root/'correspondencias.csv',[duplicate,self.rows[1],unmatched,self.rows[0]])
        pairs, report = select_pairs(self.root)
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0][1],STAMP)
        self.assertEqual(report,{'filas':4,'sin_asociacion':1,'duplicadas_omitidas':1})

    def test_rotated_pose_applies_to_original_and_corrected(self):
        q = float(np.sqrt(.5))
        write_csv(self.trajectory,[dict(tiempo_ns=STAMP+i*100000000,tx=3,ty=4,tz=5,
                                      qx=0,qy=0,qz=q,qw=q) for i in range(2)])
        self.run_accumulation()
        original = read_ply(self.output/'original.ply')
        filtered = read_ply(self.output/'filtrada.ply')
        np.testing.assert_allclose(original[:2],[[3,4,15],[3,4.5,17]])
        np.testing.assert_allclose(filtered[:2],[[3,4,25],[3,5,29]],atol=1e-5)

    def test_model_constructed_once_and_only_after_all_geometry_validation(self):
        predictor = Predictor()
        with patch('spf_tool.cli.InferenceSession',return_value=predictor) as constructor:
            accumulate(self.root,self.trajectory,self.output)
        constructor.assert_called_once()
        self.assertEqual(predictor.calls,2)
        # Corrupt the second capture: even the first inference must not start.
        self.output = self.work/'other-output'
        (self.root/self.rows[1]['imagen']).write_bytes(b'invalid image')
        self.manifest['input_signature'] = sequence_signature(self.root)
        self.save_manifest()
        with patch('spf_tool.cli.InferenceSession') as constructor:
            with self.assertRaises(OSError):
                accumulate(self.root,self.trajectory,self.output)
        constructor.assert_not_called()

    def test_model_initialization_failure_cleans_stage(self):
        with patch('spf_tool.cli.InferenceSession',side_effect=RuntimeError('model failure')):
            with self.assertRaisesRegex(RuntimeError,'model failure'):
                accumulate(self.root,self.trajectory,self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.work.glob('.result-*')),[])

    def test_geometry_corruption_fails_before_any_prediction(self):
        np.save(self.root/self.rows[1]['nube'],np.zeros(3))
        self.manifest['input_signature'] = sequence_signature(self.root)
        self.save_manifest()
        predictor = Predictor()
        with self.assertRaisesRegex(ValueError,'XYZ'):
            self.run_accumulation(predictor)
        self.assertEqual(predictor.calls,0)
        self.assertFalse(self.output.exists())

    def test_wrong_signature_and_missing_pose_fail_before_prediction(self):
        predictor = Predictor()
        self.manifest['input_signature'] = 'wrong'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError,'input_signature'):
            self.run_accumulation(predictor)
        self.manifest['input_signature'] = sequence_signature(self.root)
        self.save_manifest()
        write_csv(self.trajectory,[dict(tiempo_ns=STAMP,tx=0,ty=0,tz=0,qx=0,qy=0,qz=0,qw=1)])
        with self.assertRaisesRegex(ValueError,'timestamps'):
            self.run_accumulation(predictor)
        self.assertEqual(predictor.calls,0)

    def test_nonunit_quaternion_and_float_timestamp_rejected(self):
        for stamp, qw in [(STAMP,2),(str(float(STAMP)),1)]:
            write_csv(self.trajectory,[dict(tiempo_ns=stamp,tx=0,ty=0,tz=0,qx=0,qy=0,qz=0,qw=qw)])
            with self.assertRaises(ValueError):
                self.run_accumulation()
        self.assertFalse(self.output.exists())

    def test_prediction_failure_removes_staging_and_final(self):
        with self.assertRaisesRegex(RuntimeError,'synthetic'):
            self.run_accumulation(Predictor(fail_at=2))
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.work.glob('.result-*')),[])

    def test_does_not_overwrite_existing_output(self):
        self.output.mkdir()
        sentinel = self.output/'keep'
        sentinel.write_text('keep')
        with self.assertRaises(ValueError):
            self.run_accumulation()
        self.assertEqual(sentinel.read_text(),'keep')

    def test_reject_unsafe_referenced_path_even_unmatched(self):
        write_csv(self.root/'correspondencias.csv',[dict(self.rows[0],imagen='../poses.csv',nube='')])
        with self.assertRaisesRegex(ValueError,'fuera'):
            select_pairs(self.root)

    def test_reject_mismatched_capture_frames(self):
        for field in ('frame_lidar','frame_camara'):
            with self.subTest(field=field):
                write_csv(self.root/'correspondencias.csv',[dict(self.rows[0],**{field:'wrong_frame'})])
                with self.assertRaisesRegex(ValueError,'Frames'):
                    select_pairs(self.root)

    def test_reject_truncated_and_extra_csv_values(self):
        path = self.root/'correspondencias.csv'
        for malformed in ('imagenes/only.png', ',,,,,,extra'):
            with self.subTest(row=malformed):
                write_csv(path,self.rows)
                with path.open('a',encoding='utf-8') as stream:
                    stream.write(malformed+'\n')
                with self.assertRaisesRegex(ValueError,'truncada|extra'):
                    select_pairs(self.root)

    def test_changed_input_during_inference_is_not_published(self):
        predictor = Predictor()
        original_predict = predictor.predict

        def mutate(rgb,depth_input):
            (self.root/'resumen.json').write_text('{"changed":true}')
            return original_predict(rgb,depth_input)

        predictor.predict = mutate
        with self.assertRaisesRegex(ValueError,'cambió'):
            self.run_accumulation(predictor)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.work.glob('.result-*')),[])

    def test_nonfinite_report_is_not_published(self):
        predictor = Predictor()
        original_predict = predictor.predict

        def nonfinite_info(rgb,depth_input):
            mask,predicted,filtered,_ = original_predict(rgb,depth_input)
            return mask,predicted,filtered,{'invalid':float('nan')}

        predictor.predict = nonfinite_info
        with self.assertRaises(ValueError):
            self.run_accumulation(predictor)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.work.glob('.result-*')),[])


if __name__ == '__main__':
    unittest.main()
