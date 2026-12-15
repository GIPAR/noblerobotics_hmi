from pathlib import Path
import hashlib,json,sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_map_store import MapStore


def test_archive_preserves_metric_depth_calibration_and_capture_identity_without_pickle(tmp_path):
    store=MapStore(tmp_path,'map',tmp_path/'unknown.world')
    rgb=np.arange(60,dtype=np.uint8).reshape(4,5,3)
    depth=np.arange(20,dtype=np.float32).reshape(4,5)/10;depth[0,0]=np.nan;depth[0,1]=np.inf
    packet=(rgb,depth,np.eye(3),np.eye(4),12.5,123.)
    digest=hashlib.sha256(b'exact inference jpeg').hexdigest()
    result=store.archive_rgbd('view-1',packet,{'x':1.,'yaw':.2},digest)
    with np.load(store.session_dir/result['file'],allow_pickle=False) as data:
        np.testing.assert_array_equal(data['depth'],depth)
        np.testing.assert_array_equal(data['rgb'],rgb)
        np.testing.assert_array_equal(data['k'],np.eye(3))
        assert str(data['map_id'])==store.manifest['map_id']
        assert str(data['image_sha256'])==digest
        assert json.loads(str(data['capture']))['yaw']==.2
        assert float(data['stamp'])==12.5
    before=(store.session_dir/result['file']).read_bytes()
    assert store.archive_rgbd('view-2',packet,{},digest,quota_bytes=1)['status']=='quota_reached'
    assert (store.session_dir/result['file']).read_bytes()==before
    assert not list(store.session_dir.glob('*.tmp'))
    with pytest.raises(ValueError):store.archive_rgbd('../view-1',packet,{},digest)
    with pytest.raises(ValueError):store.archive_rgbd('view-1',packet,{},'0'*64)
    store.new_session()
    assert store.archive_rgbd('view-1',packet,{},digest)['status']=='stored'
