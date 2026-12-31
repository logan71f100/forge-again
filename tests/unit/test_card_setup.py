"""Unit tests for card_setup: which PyTorch a machine gets, which compiled extras, and that an extra
is only ever the file or the source it was written for.

    python -B tests/unit/test_card_setup.py

Nothing is downloaded, compiled or installed: nvidia-smi, the download, the compiler and pip are stand-ins.
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import card_setup as cs

TI = dict(name='NVIDIA GeForce RTX 2080 Ti', memory_mb=11264, driver=(617, 42))
GTX = dict(name='NVIDIA GeForce GTX 1080 Ti', memory_mb=11264, driver=(617, 42))
NEW = dict(name='NVIDIA GeForce RTX 4070', memory_mb=12282, driver=(617, 42))
WHEEL = b'a wheel, as far as anyone here can tell'
URL = 'https://example.invalid/releases/part-1.0-cp312-cp312-win_amd64.whl'
T216 = '2.16.0+cu132'


def a_target(**changes):
    target = dict(generations=('20-series',), environ={'ARCHS': '7.5'},
                  builds=[dict(system=sys.platform, python=sys.version_info[:2], torch=T216, url=URL,
                               sha256=hashlib.sha256(WHEEL).hexdigest(), size_mb=3.5)])
    target.update(changes)
    return target


def a_part(builds=None, **changes):
    """A part with one target; builds=[] leaves it without a ready-made copy."""
    part = dict(name='a-part', package='a-part', module='a_part', what='A part for 20-series cards', gain='Faster.',
                project='https://example.invalid/project', licence='MIT',
                skip_env='FORGE_NO_A_PART', skip_arg='--no-a-part',
                targets=[a_target() if builds is None else a_target(builds=builds)],
                source=dict(archive='https://example.invalid/src.zip', folder='src-1', edits=[]))
    part.update(changes)
    return part


class Generation(unittest.TestCase):
    def test_names_as_nvidia_smi_gives_them(self):
        for name, generation in (
                ('NVIDIA GeForce RTX 5080', '50-series'), ('NVIDIA GeForce RTX 4090', '40-series'), ('NVIDIA RTX 2000 Ada Generation', '40-series'),
                ('NVIDIA GeForce RTX 3060', '30-series'), ('NVIDIA GeForce RTX 2050', '30-series'), ('NVIDIA RTX A4000', '30-series'),
                ('NVIDIA GeForce RTX 2080 Ti', '20-series'), ('NVIDIA GeForce RTX 2070 SUPER', '20-series'), ('nvidia geforce rtx 2060', '20-series'),
                ('GeForce RTX 2080 with Max-Q Design', '20-series'), ('NVIDIA TITAN RTX', '20-series'), ('Quadro RTX 5000', '20-series'),
                ('Tesla T4', '20-series'), ('Quadro RTX 4000', '20-series'), ('Quadro RTX 3000', '20-series'), ('NVIDIA RTX 5000 Ada Generation', '40-series'),
                ('NVIDIA RTX PRO 6000 Blackwell', '50-series'), ('NVIDIA GeForce GTX 1660 Ti', 'GTX 16-series'), ('NVIDIA T1000', 'GTX 16-series'),
                ('NVIDIA GeForce GTX 1080 Ti', '10-series or older'), ('NVIDIA GeForce GTX 970', '10-series or older'),
                ('Quadro P2000', '10-series or older'), ('NVIDIA TITAN Xp', '10-series or older'), ('Tesla V100-SXM2-16GB', '10-series or older')):
            found = cs.generation_of(name)
            self.assertEqual(found and found['name'], generation, name)


class Plan(unittest.TestCase):
    def test_20_series_and_newer_get_the_newest_pytorch(self):
        for card in (TI, NEW, dict(TI, name='NVIDIA GeForce GTX 1660 Ti')):
            self.assertEqual(cs.plan_for('nvidia', [card], {}), ('cuda13', None))

    def test_a_card_cuda_13_left_behind_gets_the_build_forge_ran_on_before(self):
        name, note = cs.plan_for('nvidia', [GTX], {})
        self.assertEqual(name, 'cuda12')
        self.assertIn('GTX 1080 Ti is older than the 20-series', note)
        self.assertEqual(cs.PLANS['cuda12']['torch'], '2.13.0+cu126')

    def test_a_driver_too_old_for_cuda_13_gets_no_other_pytorch_and_is_told_to_update(self):
        old = [dict(TI, driver=(572, 83))]
        self.assertEqual(cs.plan_for('nvidia', old, {}), ('cuda13', None))
        first, second = cs.driver_too_old('nvidia', old, {})
        self.assertIn('RTX 2080 Ti: the NVIDIA driver is 572.83', first)
        self.assertIn('needs 580 or newer', first)
        self.assertIn('Update the driver (https://www.nvidia.com/drivers', second)
        self.assertEqual(cs.driver_too_old('nvidia', [dict(TI, driver=(580, 0))], {}), [])
        self.assertEqual(cs.driver_too_old('nvidia', [dict(TI, driver=())], {}), [])          # unknown: not held against it
        self.assertEqual(cs.driver_too_old('nvidia', [], {}), [])
        self.assertEqual(cs.driver_too_old('cpu', old, {}), [])                               # the card is not used
        self.assertEqual(cs.driver_too_old('nvidia', old, {'FORGE_TORCH_PLAN': 'cuda12'}), [])
        self.assertEqual(cs.driver_too_old('nvidia', old, {'TORCH_COMMAND': 'pip install torch'}), [])


    def test_other_kinds_of_machine_have_their_own(self):
        for kind in ('rocm', 'mps', 'cpu'):
            self.assertEqual(cs.plan_for(kind, [], {}), (kind, None))
            self.assertIn(kind, cs.PLANS)


class Torch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.said, self.pips, self.have = [], [], {'torch': '', 'torchvision': ''}
        self.fail_pip = None
        self.modules = set()            # compiled parts that can be imported
        self.packages = []              # what installed_packages() answers, call after call
        self.found = dict(ok=True, capability=[7, 5], built_for=['sm_75', 'sm_80'])

    def go(self, cards=(TI,), environ=None, **more):
        def pip(args, quiet=False):
            self.pips.append(list(args))
            return self.fail_pip
        return cs.install_torch(environ or {}, list(cards), say=self.said.append, pip=pip, verify=lambda: self.found,
                                installed=lambda p: self.have[p], here=self.dir.name, has_module=lambda m: m in self.modules,
                                packages=lambda: self.packages.pop(0) if self.packages else {}, **more)

    def test_a_driver_that_is_too_old_stops_the_start_and_changes_nothing(self):
        old = [dict(TI, driver=(572, 83))]
        for have in ({'torch': '', 'torchvision': ''}, {'torch': '2.13.0+cu126', 'torchvision': '0.28.0+cu126'},
                     {'torch': T216, 'torchvision': '0.29.2+cu132'}):
            self.have, self.said = have, []
            self.assertEqual(self.go(cards=old), 1)
            self.assertEqual(self.go(cards=old, again=True), 1)
            self.assertEqual(self.pips, [])
            self.assertIn('[card] NVIDIA GeForce RTX 2080 Ti: the NVIDIA driver is 572.83', self.said[0])
            self.assertIn('Update the driver', self.said[1])
        self.have = {'torch': '', 'torchvision': ''}
        self.assertEqual(self.go(cards=old, environ={'FORGE_TORCH_PLAN': 'cuda12'}), 0)        # the user's own choice
        self.assertIn('torch==2.13.0+cu126', self.pips[0])

    def test_the_cuda_runtime_of_the_pytorch_that_went_is_removed(self):
        self.have = {'torch': '2.13.0+cu126', 'torchvision': '0.28.0+cu126'}
        old = {'torch': {'nvidia-cublas-cu12', 'nvidia-cudnn-cu12', 'sympy'}, 'nvidia-cublas-cu12': set(), 'nvidia-cudnn-cu12': {'nvidia-cublas-cu12'},
               'onnxruntime-gpu': {'nvidia-cudnn-cu12'}, 'nvidia-nvtx-cu12': set(), 'sympy': set()}
        new = {'torch': {'cuda-toolkit', 'sympy'}, 'cuda-toolkit': {'nvidia-cublas'}, 'nvidia-cublas': set(), 'nvidia-cublas-cu12': set(),
               'nvidia-cudnn-cu12': {'nvidia-cublas-cu12'}, 'onnxruntime-gpu': {'nvidia-cudnn-cu12'}, 'nvidia-nvtx-cu12': set(), 'sympy': set()}
        self.packages = [old, new]
        self.assertEqual(self.go(), 0)
        # nvtx went with the old PyTorch; cudnn and the cublas under it stay, another package asks for them
        self.assertEqual(self.pips[-1], ['uninstall', '-y', 'nvidia-nvtx-cu12'])
        self.assertTrue(any('Removing the CUDA runtime' in line for line in self.said))


    def test_a_moment_without_a_card_never_swaps_a_working_pytorch(self):
        self.have = {'torch': '2.16.0+cu132', 'torchvision': '0.29.2+cu132'}
        self.assertEqual(self.go(cards=()), 0)                              # nvidia-smi said nothing this time
        self.assertEqual(self.go(cards=(), environ={'FORGE_GPU': 'cpu'}), 0)    # and start.sh then says "cpu"
        self.assertEqual((self.pips, self.said), ([], []))
        self.assertEqual(self.go(cards=(), environ={'FORGE_TORCH_PLAN': 'cpu'}), 0)     # asked for by name: done
        self.assertEqual(self.pips[0][1], 'torch==2.13.0+cpu')


    def test_a_fresh_machine_gets_its_build_and_is_told_which(self):
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.pips, [cs.torch_pip_args(cs.PLANS['cuda13'], {})])
        self.assertIn('RTX 2080 Ti: installing PyTorch 2.16.0 for CUDA 13.2', self.said[0])

    def test_nothing_is_done_or_said_when_it_is_there(self):
        self.have = {'torch': '2.16.0+cu132', 'torchvision': '0.29.2+cu132'}
        self.assertEqual(self.go(), 0)
        self.assertEqual((self.pips, self.said), ([], []))


    def test_replacing_a_pytorch_removes_the_parts_compiled_for_it(self):
        self.have = {'torch': '2.13.0+cu126', 'torchvision': '0.28.0+cu126'}
        part = cs.PARTS[0]
        cs.write_state({'installed': {part['name']: '2.13.0+cu126'}, 'failed': {}}, self.dir.name)
        self.go()
        self.assertEqual(self.pips[0], ['uninstall', '-y', part['package']])
        self.assertEqual(self.pips[1][:2], ['install', 'torch==2.16.0+cu132'])
        self.assertNotIn('installed', cs.read_state(self.dir.name))
        self.assertTrue(any('replaces PyTorch 2.13.0+cu126' in line for line in self.said))


class InFolder(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.folder = self.dir.name

    def download(self, payload):
        def fake(url, out):
            self.fetched = url
            with open(out, 'wb') as f:
                f.write(payload)
        return fake


class ReadyMade(InFolder):


    def test_any_other_file_is_refused_and_removed(self):
        build = a_target()['builds'][0]
        with self.assertRaises(IOError) as raised:
            cs.fetch(build, self.folder, self.download(WHEEL + b'!'))
        self.assertIn('not the file expected', str(raised.exception))
        self.assertEqual(os.listdir(self.folder), [])


class Source(InFolder):
    def archive(self, files):
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as z:
            for name, text in files.items():
                z.writestr(name, text)
        return self.download(data.getvalue())

    SOURCE = dict(archive='https://example.invalid/src.zip', folder='src-1', edits=[('setup.py', 'packages=[a, examples]', 'packages=[a]')])


    def test_an_archive_cannot_write_outside_its_folder(self):
        with self.assertRaises(IOError) as raised:
            cs.unpack_source(self.SOURCE, self.folder, self.archive({'../escaped.txt': 'x', 'src-1/setup.py': 'packages=[a, examples]\n'}))
        self.assertIn('outside its folder', str(raised.exception))
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.folder), 'escaped.txt')))


class Part(InFolder):
    def setUp(self):
        super().setUp()
        self.said, self.pips, self.compiled, self.fetches = [], [], [], []
        self.there, self.tools, self.fail_pip, self.fail_compile, self.payload = False, (dict(cuda='c', vcvars=None), None), None, None, WHEEL

    def go(self, part=None, cards=(TI,), kind='nvidia', argv=('launch.py',), environ=None, now=1000.0, torch=T216):
        def fetch(build, folder):
            self.fetches.append(build['url'])
            return cs.fetch(build, folder, self.download(self.payload))
        def pip(args, quiet=False):
            self.pips.append(list(args))
            return self.fail_pip
        def compile_part(part, target, folder, tools, here=None):
            self.assertEqual(here, self.folder)
            self.compiled.append(tools)
            self.compiled_for = target
            if self.fail_compile:
                raise IOError(self.fail_compile)
            return os.path.join(folder, 'compiled.whl')
        return cs.install_part(part or a_part(), list(cards), kind, list(argv), environ or {}, here=self.folder, say=self.said.append, now=now,
                               torch_version=torch, installed=lambda m: self.there, fetch=fetch, pip=pip,
                               tools_for=lambda t: self.tools, compile_part=compile_part)

    def test_a_card_of_its_generation_gets_the_ready_made_copy_and_is_told_whose_it_is(self):
        self.assertEqual(self.go(), 'fetched')
        self.assertEqual(self.fetches, [URL])
        self.assertEqual(self.pips[-1][:3], ['install', '--no-deps', '--force-reinstall'])
        self.assertTrue(self.pips[-1][3].endswith('part-1.0-cp312-cp312-win_amd64.whl'))
        text = '\n'.join(self.said)
        for piece in ('RTX 2080 Ti', 'https://example.invalid/project', 'MIT licence', '3.5 MB', 'FORGE_NO_A_PART=1', 'installed. Faster.'):
            self.assertIn(piece, text)
        self.assertEqual(cs.read_state(self.folder)['installed'], {'a-part': T216})
        self.assertEqual(self.compiled, [])


    def test_without_a_ready_made_copy_it_is_compiled_here(self):
        self.assertEqual(self.go(part=a_part(builds=[])), 'compiled')
        self.assertEqual(self.compiled, [dict(cuda='c', vcvars=None)])
        self.assertEqual(self.fetches, [])
        self.assertTrue(self.pips[-1][3].endswith('compiled.whl'))
        self.assertTrue(any('compiled here' in line and 'a minute or so' in line for line in self.said))


    def test_a_wrong_file_is_never_handed_to_pip(self):
        self.payload = WHEEL + b'tampered'
        self.assertEqual(self.go(), 'failed')
        self.assertEqual(self.pips, [])
        self.assertTrue(any('WARNING' in line and 'not the file expected' in line for line in self.said))


class TheParts(unittest.TestCase):


    def test_installing_parts_never_stops_a_start(self):
        calls = []
        def boom(*a, **k):
            calls.append(1)
            raise IOError('boom')
        with tempfile.TemporaryDirectory() as folder:
            done = cs.install_parts(['launch.py'], {}, [TI], here=folder, say=lambda line: None, torch_version=T216, installed=lambda m: False,
                                    fetch=boom, pip=boom, tools_for=lambda t: (dict(cuda='c', vcvars=None), None), compile_part=boom)
        self.assertEqual(done, 0)
        self.assertTrue(calls)


if __name__ == '__main__':
    unittest.main()
