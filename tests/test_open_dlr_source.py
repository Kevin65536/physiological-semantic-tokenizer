from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/scripts"))
import fetch_open_dlr as fetch
from src.data import dlr_native as native
from src.data.dlr_release import RemoteZip


def test_exact_range_transport_and_crc(tmp_path):
    output = BytesIO()
    native_data = np.arange(1024,dtype="<f4").tobytes()
    with ZipFile(output,"w",compression=ZIP_DEFLATED) as z:
        z.writestr("01.eeg",native_data)
    packed = output.getvalue()

    def read(url,total,start=None,stop=None,expected_etag=None):
        assert total == len(packed)
        assert 0 <= start <= stop < total
        return packed[start:stop+1], dict(etag="fixture")

    archive = RemoteZip.open("https://osf.io/download/mr5y3/",len(packed),1024,fetch=read)
    item=archive.members[0]
    dest=tmp_path/"01.eeg"
    receipt=fetch.chunked_member(archive,item,dest,71,fetch=read)
    assert receipt["crc32"]==f"{item.CRC:08x}"
    assert len(dest.read_bytes()) == len(native_data) and dest.read_bytes()==native_data
    begin, _=receipt["range"]
    tampered=bytearray(packed)
    # Rejection of substituted local member identity before any data exposure.
    tampered[begin-len("01.eeg")]=ord("9")
    packed=bytes(tampered)
    with pytest.raises(ValueError,match="filename"):
        fetch.chunked_member(archive,item,tmp_path/"unexpected.eeg",71,fetch=read)
    assert not (tmp_path/"unexpected.eeg").exists()


def synthetic_markers():
    rng=np.random.default_rng(2963)
    start=np.arange(8,dtype=float)*300+70
    stop=start+270
    s2=np.concatenate([np.rint(500*(t+20+np.cumsum(rng.integers(17,23,size=11))))/500 for t in start])
    offset,speed=20.5,1+7e-6
    stages={"S 1":start,"S 2":s2,"S 8":stop}
    markers=[dict(code=kind,sample=int(t*500+1)) for kind,values in stages.items() for t in values]
    opt=dict(median_interval_s=.098304,interval_max_deviation_s=0.,
        stimuli={str(i):dict(code=k[-1],onset_s=list(offset+speed*vals)) for i,(k,vals) in enumerate(stages.items())})
    return markers,opt


def test_s2_unique_missing_marker_and_independent_holdout():
    markers,opt=synthetic_markers()
    raw=native.aligned_events(markers,opt,1_400_000)
    assert len(raw["events"])==88
    assert raw["held_s8_max_abs_residual_s"]<.003
    assert [x["event"] for x in raw["events"] if x["block"]==7]==list(range(11))
    cut=next(i for i,row in enumerate(markers) if row["code"]=="S 2")+5
    subset=markers[:cut]+markers[cut+1:]
    q=native.aligned_events(subset,opt,1_400_000)
    assert len(q["events"])==87
    assert q["unmatched_within_block"]==[dict(block=0,event=5,reason="unpaired_optical_S2")]
    opt["stimuli"]["2"]["onset_s"][2]+=.45
    with pytest.raises(ValueError,match="held stimulus clock"):
        native.aligned_events(markers,opt,1_400_000)


def test_bv_calibration_and_native_scope(tmp_path):
    subject="01"
    vhdr,vmrk=(tmp_path/native.native_filename(subject,role) for role in ("vhdr","vmrk"))
    names=(*native.EEG_CHANNELS,*(f"e{i}" for i in range(26)))
    vhdr.write_text(
        "[Common Infos]\nDataFile=01.eeg\nMarkerFile=01.vmrk\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nNumberOfChannels=32\nSamplingInterval=2000\n"
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n"+
        "\n".join(f"Ch{i+1}={channel},,0.2,µV" for i,channel in enumerate(names))+"\n[Comment]\nprivate")
    vmrk.write_text("[Common Infos]\nDataFile=01.eeg\n[Marker Infos]")
    unit=native.brainvision_header(vhdr,vmrk,subject,32*4*11)
    assert unit["resolutions_uv"] == (.2,)*6 and unit["samples"]==11
    with pytest.raises(ValueError,match="only admits"):
        native.load_dlr_record(tmp_path,"01",split="test")
    with pytest.raises(ValueError,match="only admits"):
        native.load_dlr_record(tmp_path,"02",split="train")


def test_same_source_optical_support():
    p = dict(wavelengths_nm=(760.,850.),pairs=[
        dict(source=1,detector=10,distance_mm=8.3),dict(source=2,detector=20,distance_mm=10),
        dict(source=1,detector=11,distance_mm=30),dict(source=2,detector=21,distance_mm=39),
        dict(source=3,detector=29,distance_mm=46)])
    values=native.pair_geometry(p)
    assert [x["same_source_short_detector"] for x in values]==[None,None,10,20,None]


def test_reject_crc_mismatch_before_publishing(tmp_path):
    buf=BytesIO()
    with ZipFile(buf,"w") as archive:
        archive.writestr("01.eeg",b"known-native-data")
    packet=bytearray(buf.getvalue())

    def read(url,total,start=None,stop=None,expected_etag=None):
        return bytes(packet[start:stop+1]),{"etag":"fixture"}

    reader=RemoteZip.open("https://osf.io/download/mr5y3/",len(packet),4096,fetch=read)
    record=reader.members[0]
    packet[record.header_offset+30+len(record.filename)] ^= 1
    target=tmp_path/"01.eeg"
    with pytest.raises(ValueError,match="CRC"):
        fetch.chunked_member(reader,record,target,7,fetch=read)
    assert not target.exists()


def test_native_optical_reader_reorders_measurements_and_masks_missing(tmp_path):
    import h5py

    path=tmp_path/"fixture.snirf"
    with h5py.File(path,"w") as f:
        block=f.create_group("nirs/data1")
        block["time"]=np.arange(5)*.098304
        data=np.arange(20,dtype=float).reshape(5,4)+1
        data[2,0]=0
        data[3,1]=np.nan
        block["dataTimeSeries"]=data
        for i,(s,d,w) in enumerate(((2,3,2),(1,1,1),(2,3,1),(1,1,2)),1):
            record=block.create_group(f"measurementList{i}")
            for name,value in (("sourceIndex",s),("detectorIndex",d),("wavelengthIndex",w)):
                record[name]=value
    pair=[dict(source=1,detector=1),dict(source=2,detector=3)]
    t,values,mask = native.read_optical(path,pair,5,.098304)
    np.testing.assert_allclose(t,np.arange(5)*.098304)
    np.testing.assert_array_equal(values,data[:,[1,3,2,0]].reshape(5,2,2))
    assert not mask[2,1,1] and not mask[3,0,0] and mask.sum()==18
