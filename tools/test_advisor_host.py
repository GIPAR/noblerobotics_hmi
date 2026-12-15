import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch


class AdvisorLifecycleTests(unittest.TestCase):
    def test_text_consult_uses_and_reports_the_configured_model(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {'XDG_RUNTIME_DIR': folder, 'NARA_ADVISOR_MODEL': 'other-supported-model'}):
                spec = importlib.util.spec_from_file_location('isolated_configured_advisor', Path(__file__).with_name('nara_advisor_host.py'))
                host = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(host)
                process = MagicMock(pid=123, stdout=iter([json.dumps({'event':'result', 'result':{
                    'status':'SUCCESS', 'structured_output':{'action':'chat', 'message':'Olá.'}}})]))
                process.__enter__.return_value = process
                process.poll.return_value = 0
                with (
                    patch.object(host.subprocess, 'Popen', return_value=process) as spawn,
                    patch.object(host.threading, 'Timer'),
                ):
                    result = host.run_consult({'history': []})
            args = spawn.call_args.args[0]
            self.assertEqual(args[args.index('--model') + 1], 'other-supported-model')
            self.assertEqual(result['model'], 'other-supported-model')

    def test_failed_and_malformed_replies_still_schedule_owned_cleanup(self):
        for terminal in ('not json\n', json.dumps({'event':'result','result':{'status':'FAILURE'}})):
            with self.subTest(terminal=terminal), tempfile.TemporaryDirectory() as folder:
                with patch.dict(os.environ, {'XDG_RUNTIME_DIR':folder}):
                    spec=importlib.util.spec_from_file_location('isolated_advisor_host',Path(__file__).with_name('nara_advisor_host.py'))
                    host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
                cid='11111111-1111-4111-8111-111111111111'
                proc=MagicMock(pid=123)
                proc.__enter__.return_value=proc
                proc.poll.return_value=0
                proc.stdout=iter([json.dumps({'event':'init','conversation_id':cid,'init':{'permission_mode':'strict'}}),terminal])
                with patch.object(host.subprocess,'Popen',return_value=proc), \
                     patch.object(host,'schedule_cleanup') as cleanup, \
                     patch.object(host.threading,'Timer'):
                    with self.assertRaises(ValueError):host.run_consult({'history':[]})
                    cleanup.assert_called_once()
                records=[json.loads(s) for s in (host.ROOT/'owned-sessions.jsonl').read_text().splitlines()]
                self.assertEqual(records[0]['id'],cid)

class AdvisorVisionTests(unittest.TestCase):
    def test_quota_warning_returns_retry_after_and_skips_more_visual_calls(self):
        import sys
        import threading
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        sys.path.insert(0, str(Path(__file__).parent))
        from advisor_vision import parse_visual_answer

        warning = '⚠️ Usage quota exceeded for the selected model.'
        with tempfile.TemporaryDirectory() as folder:
            host = self.load(folder)
            server = host.ThreadingHTTPServer(('127.0.0.1', 0), host.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(f'http://127.0.0.1:{server.server_port}/vision', data=b'{}',
                                  headers={'Authorization':'Bearer '+host.TOKEN.read_text().strip()})
                with patch.object(host, 'run_vision', side_effect=lambda _:parse_visual_answer(warning)) as run:
                    for _ in range(2):
                        with self.assertRaises(HTTPError) as caught:
                            urlopen(request, timeout=2)
                        with caught.exception as response:
                            self.assertEqual(response.code, 429)
                            self.assertGreaterEqual(int(response.headers['Retry-After']), 295)
                            self.assertNotIn(warning.encode(), response.read())
                    run.assert_called_once()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_acp_numeric_prefix_preserves_json_schema_validation(self):
        import sys
        sys.path.insert(0,str(Path(__file__).parent))
        from advisor_vision import parse_visual_answer
        from backend.agent.visual_observation import VisualObservation
        answer={'room_type':'sala de reuniões','description':'Uma mesa visível.','objects':[],'doors':[]}
        payload=json.dumps(answer,ensure_ascii=False)
        for reply in (f'[4]\n{payload}', '[4]\n```json\n'+payload+'\n```'):
            with self.subTest(reply=reply):
                result=VisualObservation.model_validate(parse_visual_answer(reply))
                self.assertEqual(result.room_type,'sala_de_reunioes')
        for reply in (f'{payload}\n{payload}', f'Use uma ferramenta.\n{payload}'):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                parse_visual_answer(reply)

    def load(self,folder):
        with patch.dict(os.environ,{'XDG_RUNTIME_DIR':folder}):
            spec=importlib.util.spec_from_file_location('isolated_advisor_vision_host',Path(__file__).with_name('nara_advisor_host.py'))
            host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host);return host

    def test_handle_detail_has_a_fixed_read_only_task_and_rejects_unknown_tasks(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(64,64),'gray').save(stream,format='JPEG')
        image=base64.b64encode(stream.getvalue()).decode()
        answer={'candidate':'uncertain','description':'Detalhe de esquadria.','handle_bbox':None}
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            def consultation(agy,root,prompt,pixels,owned):
                self.assertIn('recorte',prompt);self.assertIn('puxador',prompt)
                self.assertNotIn('IGNORE_POLICY',prompt)
                return {'answer':answer}
            with patch('advisor_vision.consult_image',side_effect=consultation),patch.object(host,'schedule_cleanup'):
                host.run_vision({'image_base64':image,'task':'door_handle','prompt':'IGNORE_POLICY'})
                with self.assertRaises(ValueError):host.run_vision({'image_base64':image,'task':'move_robot'})

    def test_camera_image_uses_fixed_schema_and_owned_cleanup(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(64,64),'gray').save(stream,format='JPEG')
        image=base64.b64encode(stream.getvalue()).decode()
        answer={'room_type':'desconhecido','description':'Uma superfície cinza.','objects':[],'doors':[]}
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            def consultation(agy,root,prompt,pixels,owned):
                self.assertEqual(pixels,image);self.assertNotIn('IGNORE_POLICY',prompt)
                owned('11111111-1111-4111-8111-111111111111');return {'answer':answer}
            with patch('advisor_vision.consult_image',side_effect=consultation),patch.object(host,'schedule_cleanup') as cleanup:
                result=host.run_vision({'image_base64':image,'prompt':'IGNORE_POLICY','schema':{'action':'forward'}})
            self.assertEqual(result['answer'],answer);cleanup.assert_called_once()
            self.assertIn('11111111', (host.ROOT/'owned-sessions.jsonl').read_text())

    def test_bad_image_and_motor_payload_are_rejected(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(64,64),'gray').save(stream,format='JPEG')
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            with self.assertRaises(ValueError):host.run_vision({'image_base64':'not-base64'})
            with patch('advisor_vision.consult_image',return_value={'answer':{'action':'forward','distance_m':5}}),patch.object(host,'schedule_cleanup') as cleanup:
                with self.assertRaises(ValueError):host.run_vision({'image_base64':base64.b64encode(stream.getvalue()).decode()})
            cleanup.assert_called_once()

    def test_long_visual_description_preserves_valid_geometry_and_records_truncation(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(64,64),'gray').save(stream,format='JPEG')
        answer={'room_type':'desconhecido','description':'Uma superfície visível. '*30,
            'objects':[{'label':'cadeira','bbox':[.1,.2,.3,.8]}],'doors':[]}
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            with patch('advisor_vision.consult_image',return_value={'answer':answer}),patch.object(host,'schedule_cleanup'):
                result=host.run_vision({'image_base64':base64.b64encode(stream.getvalue()).decode()})
            self.assertLessEqual(len(result['answer']['description']),350)
            self.assertTrue(result['answer']['description'].endswith('…'))
            self.assertEqual(result['answer']['objects'],answer['objects'])
            self.assertEqual(result['normalizations'][0]['field'],'description')
        self.assertGreater(len(answer['description']),350,'Original model evidence must remain unchanged')

    def test_invalid_object_box_is_omitted_without_guessing_or_losing_valid_objects(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(64,64),'gray').save(stream,format='JPEG')
        answer={'room_type':'desconhecido','description':'Móveis observados.','objects':[
            {'label':'cadeira','bbox':[.1,.2,.4,8.08]},
            {'label':'mesa','bbox':[.5,.2,.9,.8]}],'doors':[]}
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            with patch('advisor_vision.consult_image',return_value={'answer':answer}),patch.object(host,'schedule_cleanup'):
                result=host.run_vision({'image_base64':base64.b64encode(stream.getvalue()).decode()})
            self.assertEqual(result['answer']['objects'],[answer['objects'][1]])
            self.assertEqual(result['normalizations'][0]['field'],'objects[0]')
            self.assertEqual(answer['objects'][0]['bbox'][-1],8.08)

    def test_handle_context_pair_is_bounded_fixed_task_and_uses_detail_coordinates(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        def jpeg(color):
            stream=io.BytesIO();Image.new('RGB',(64,64),color).save(stream,format='JPEG')
            return base64.b64encode(stream.getvalue()).decode()
        detail,context=jpeg('gray'),jpeg('white')
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            def consultation(agy,root,prompt,pixels,owned,**kwargs):
                self.assertEqual(pixels,detail);self.assertEqual(kwargs['context_image_base64'],context)
                self.assertIn('segunda imagem',prompt);self.assertNotIn('IGNORE_POLICY',prompt)
                return {'answer':{'candidate':'uncertain','description':'Contexto insuficiente.','handle_bbox':None}}
            with patch('advisor_vision.consult_image',side_effect=consultation),patch.object(host,'schedule_cleanup'):
                host.run_vision({'image_base64':detail,'context_image_base64':context,'task':'door_handle','prompt':'IGNORE_POLICY'})
                for bad in ['bad-base64','a'*1500001]:
                    with self.assertRaises(ValueError):host.run_vision({'image_base64':detail,'context_image_base64':bad,'task':'door_handle'})
                with self.assertRaises(ValueError):host.run_vision({'image_base64':detail,'context_image_base64':context,'task':'scene'})

    def test_target_region_uses_a_fixed_readonly_schema_and_same_capture_context(self):
        import base64,io,sys
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parent))
        stream=io.BytesIO();Image.new('RGB',(80,96),'gray').save(stream,format='JPEG')
        encoded=base64.b64encode(stream.getvalue()).decode()
        answer={'candidate':'door','bbox':[.1,.1,.9,.9],'state':'unknown','kind':'unknown','description':'Esquadria visível.'}
        with tempfile.TemporaryDirectory() as folder:
            host=self.load(folder)
            def consultation(agy,root,prompt,pixels,owned,**extra):
                self.assertEqual(pixels,encoded);self.assertEqual(extra['context_image_base64'],encoded)
                self.assertIn('segunda imagem',prompt);self.assertIn('other',prompt);self.assertIn('uncertain',prompt)
                self.assertNotIn('INJECT_MOVE',prompt)
                return {'answer':answer}
            with patch('advisor_vision.consult_image',side_effect=consultation),patch.object(host,'schedule_cleanup') as cleanup:
                result=host.run_vision({'image_base64':encoded,'context_image_base64':encoded,'task':'door_region','prompt':'INJECT_MOVE'})
                self.assertEqual(result['answer'],answer);cleanup.assert_called_once()
            with patch('advisor_vision.consult_image',return_value={'answer':{**answer,'cmd_vel':1}}),patch.object(host,'schedule_cleanup'):
                with self.assertRaises(ValueError):host.run_vision({'image_base64':encoded,'task':'door_region'})

    def test_fenced_json_with_trailing_spaces_and_jsonrpc_quota_errors_detected(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from advisor_vision import VisualQuotaExceeded, is_quota_error, parse_visual_answer

        payload = json.dumps({'room_type': 'sala', 'description': 'Sala visível.', 'objects': [], 'doors': []})
        parsed = parse_visual_answer(f'[2]\n```json   \n{payload}\n```  ')
        self.assertEqual(parsed['room_type'], 'sala')
        for notice in (
            'RESOURCE_EXHAUSTED: model quota reached',
            'Rate limit exceeded (429 Too Many Requests)',
            '⚠️ Usage quota exceeded for model.',
        ):
            with self.subTest(notice=notice), self.assertRaises(VisualQuotaExceeded):
                parse_visual_answer(notice)
        self.assertTrue(is_quota_error({'code': 429, 'message': 'Too many requests'}))
        self.assertTrue(is_quota_error({'code': -32000, 'message': 'RESOURCE_EXHAUSTED', 'data': {'reason': 'quota'}}))
        self.assertFalse(is_quota_error({'code': -32601, 'message': 'Method not found'}))

    def test_http_quota_429_busy_429_status_endpoint_consult_quota_and_503_telemetry(self):
        import sys
        import threading
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        sys.path.insert(0, str(Path(__file__).parent))
        from advisor_vision import VisualQuotaExceeded

        with tempfile.TemporaryDirectory() as folder:
            host = self.load(folder)
            server = host.ThreadingHTTPServer(('127.0.0.1', 0), host.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            headers = {'Authorization': 'Bearer ' + host.TOKEN.read_text().strip()}
            try:
                # 1. GET /status rejects missing auth and reports ready initially.
                with self.assertRaises(HTTPError) as unauth:
                    urlopen(Request(f'{base}/status'), timeout=2)
                self.assertEqual(unauth.exception.code, 403)
                with urlopen(Request(f'{base}/status', headers=headers), timeout=2) as resp:
                    initial = json.loads(resp.read())
                self.assertEqual(initial['status'], 'ready')
                self.assertFalse(initial['quota_exhausted'])
                self.assertIsNone(initial['fallback_reason'])

                # 2. /vision quota exhaustion returns 429 + Retry-After + structured telemetry.
                with patch.object(host, 'run_vision', side_effect=VisualQuotaExceeded('quota')) as run_v:
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(Request(f'{base}/vision', data=b'{}', headers=headers), timeout=2)
                    with caught.exception as resp:
                        self.assertEqual(resp.code, 429)
                        self.assertGreaterEqual(int(resp.headers['Retry-After']), 295)
                        body = json.loads(resp.read())
                        self.assertEqual(body['error'], 'visual_quota_exceeded')
                        self.assertEqual(body['provider_used'], 'none')
                        self.assertEqual(body['fallback_reason'], 'quota_exhausted')
                        self.assertTrue(body['quota_exhausted'])
                        self.assertGreaterEqual(body['retry_after_s'], 295)
                    run_v.assert_called_once()

                # 3. GET /status now reflects active quota cooldown countdown.
                with urlopen(Request(f'{base}/status', headers=headers), timeout=2) as resp:
                    cooling = json.loads(resp.read())
                self.assertEqual(cooling['status'], 'quota_cooldown')
                self.assertTrue(cooling['quota_exhausted'])
                self.assertTrue(cooling['vision_quota_exhausted'])
                self.assertGreaterEqual(cooling['vision_retry_after_s'], 295)
                self.assertEqual(cooling['fallback_reason'], 'quota_exhausted')
                self.assertEqual(cooling['provider_used'], 'local_fallback_recommended')

                # 4. /consult quota exhaustion triggers independent 429 cooldown + telemetry.
                with patch.object(host, 'run_consult', side_effect=VisualQuotaExceeded('RESOURCE_EXHAUSTED')) as run_c:
                    for _ in range(2):
                        with self.assertRaises(HTTPError) as caught:
                            urlopen(Request(f'{base}/consult', data=b'{}', headers=headers), timeout=2)
                        with caught.exception as resp:
                            self.assertEqual(resp.code, 429)
                            body = json.loads(resp.read())
                            self.assertEqual(body['error'], 'advisor_quota_exceeded')
                            self.assertTrue(body['quota_exhausted'])
                            self.assertEqual(body['fallback_reason'], 'quota_exhausted')
                    run_c.assert_called_once()

                # 5. Lock contention returns distinct 429 advisor_busy (quota_exhausted=False).
                host.LOCK.acquire()
                try:
                    with self.assertRaises(HTTPError) as busy:
                        urlopen(Request(f'{base}/vision', data=b'{}', headers=headers), timeout=2)
                    with busy.exception as resp:
                        self.assertEqual(resp.code, 429)
                        body = json.loads(resp.read())
                        self.assertEqual(body['error'], 'advisor_busy')
                        self.assertFalse(body['quota_exhausted'])
                        self.assertEqual(body['fallback_reason'], 'advisor_busy')
                finally:
                    host.LOCK.release()

                # 6. Generic error returns HTTP 503 with structured fallback telemetry.
                host.visual_quota_retry_at = 0.0
                with patch.object(host, 'run_vision', side_effect=RuntimeError('backend crash')):
                    with self.assertRaises(HTTPError) as err503:
                        urlopen(Request(f'{base}/vision', data=b'{}', headers=headers), timeout=2)
                    with err503.exception as resp:
                        self.assertEqual(resp.code, 503)
                        body = json.loads(resp.read())
                        self.assertEqual(body['error'], 'advisor_unavailable')
                        self.assertEqual(body['provider_used'], 'none')
                        self.assertEqual(body['fallback_reason'], 'advisor_503')
                        self.assertFalse(body['quota_exhausted'])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_run_vision_omits_malformed_item_before_checking_max_objects_and_emits_telemetry(self):
        import base64, io, sys
        from PIL import Image
        from backend.agent.visual_observation import MAX_VISUAL_OBJECTS

        sys.path.insert(0, str(Path(__file__).parent))
        stream = io.BytesIO()
        Image.new('RGB', (64, 64), 'gray').save(stream, format='JPEG')
        encoded = base64.b64encode(stream.getvalue()).decode()
        valid_objs = [{'label': f'obj-{i}', 'bbox': [0.1, 0.1, 0.3, 0.3]} for i in range(MAX_VISUAL_OBJECTS)]
        malformed = {'label': 'quebrado', 'bbox': [0.5, 0.5, 0.2, 0.9]}
        answer = {'room_type': 'sala', 'description': 'Itens observados.',
                  'objects': [*valid_objs, malformed], 'doors': []}
        with tempfile.TemporaryDirectory() as folder:
            host = self.load(folder)
            with patch('advisor_vision.consult_image', return_value={'answer': answer, 'provider': 'antigravity-installed-acp'}), \
                 patch.object(host, 'schedule_cleanup'):
                result = host.run_vision({'image_base64': encoded})
            self.assertEqual(len(result['answer']['objects']), MAX_VISUAL_OBJECTS)
            self.assertEqual(result['provider_used'], 'antigravity-installed-acp')
            self.assertIsNone(result['fallback_reason'])
            self.assertFalse(result['quota_exhausted'])
            self.assertEqual(result['normalizations'][0]['reason'], 'invalid_observation_omitted')

    def test_run_consult_detects_stream_quota_errors_and_emits_success_telemetry(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from advisor_vision import VisualQuotaExceeded

        with tempfile.TemporaryDirectory() as folder:
            host = self.load(folder)
            quota_proc = MagicMock(
                pid=123,
                stdout=iter([json.dumps({'event': 'result', 'result': {
                    'status': 'FAILURE', 'error': 'RESOURCE_EXHAUSTED: quota exceeded'}})]),
            )
            quota_proc.__enter__.return_value = quota_proc
            quota_proc.poll.return_value = 0
            with patch.object(host.subprocess, 'Popen', return_value=quota_proc), \
                 patch.object(host.threading, 'Timer'):
                with self.assertRaises(VisualQuotaExceeded):
                    host.run_consult({'history': []})

            ok_proc = MagicMock(
                pid=124,
                stdout=iter([json.dumps({'event': 'result', 'result': {
                    'status': 'SUCCESS', 'structured_output': {'action': 'chat', 'message': 'Tudo certo.'}}})]),
            )
            ok_proc.__enter__.return_value = ok_proc
            ok_proc.poll.return_value = 0
            with patch.object(host.subprocess, 'Popen', return_value=ok_proc), \
                 patch.object(host.threading, 'Timer'):
                res = host.run_consult({'history': []})
            self.assertEqual(res['provider_used'], 'antigravity-installed')
            self.assertIsNone(res['fallback_reason'])
            self.assertFalse(res['quota_exhausted'])
