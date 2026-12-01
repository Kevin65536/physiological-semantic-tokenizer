"""Acquire source-qualified native DLR members through authenticated OSF byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED
import zlib

import audit_open_dlr_alignment as audit
from run_dual_component_tokenizer import owner_lock
from src.data import dlr_native as native
from src.data import dlr_release as release
from src.utils.io import file_sha256


EEG_MEMBER = re.compile(r"^(\d{2})\.(vhdr|vmrk|eeg)$")
HEAD = struct.Struct("<4s5H3I2H")


def write_atomic(path, payload):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    pending.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def planned_archives(cfg):
    metadata = audit.read_contract(audit.DEFAULT)
    caps, sources = metadata["limits"], metadata["source"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {mod:pool.submit(release.RemoteZip.open, spec["download"], spec["bytes"], caps["archive_directory_bytes"])
                   for mod,spec in sources.items() if mod in ("eeg","nirs")}
        archives = {mod:job.result() for mod,job in futures.items()}
    for mod,archive in archives.items():
        if archive.metadata["directory_sha256"] != cfg["directory_sha256"][mod]:
            raise ValueError("published DLR archive directory differs from the reviewed release")
    entries = {subject:{} for subject in native.CANDIDATES}
    for member in archives["eeg"].members:
        match = EEG_MEMBER.fullmatch(member.filename)
        if match and match[1] in entries:
            entries[match[1]][match[2]] = ("eeg",member)
    for member in archives["nirs"].members:
        match = audit.OPTIC_MEMBER.fullmatch(member.filename)
        if match and match[1] in entries:
            if "nirs" in entries[match[1]]:
                raise ValueError("multiple native optical acquisitions for one recorded participant")
            entries[match[1]]["nirs"] = ("nirs",member)
    expected_wire,expected_raw = 0,0
    for entry in entries.values():
        if set(entry)!=set(native.ROLES):
            raise ValueError("preflight DLR member roster changed")
        for _,item in entry.values():
            expected_wire += item.compress_size
            expected_raw += item.file_size
            if (item.compress_type not in (ZIP_STORED,ZIP_DEFLATED)
                    or item.flag_bits & 1 or item.compress_size<=0 or item.file_size<=0):
                raise ValueError("encrypted or unsupported native ZIP member")
    if (expected_wire!=cfg["caps"]["wire_total_max_bytes"] or expected_raw!=cfg["caps"]["expanded_total_max_bytes"]):
        raise ValueError("exact reviewed DLR byte ceiling changed")
    return archives, entries


def chunked_member(archive, item, target, chunk_bytes, fetch=release.fetch_bytes):
    """Stream one vetted member into a native file, installing it only after full replay verification."""
    offset = item.header_offset
    data,_ = fetch(archive.url,archive.size,start=offset,stop=offset+HEAD.size-1,expected_etag=archive.etag)
    magic,_,flags,codec,_,_,head_crc,head_compressed,head_raw,name_bytes,extra = HEAD.unpack(data)
    expected_name = item.filename.encode("ascii")
    if (magic!=b"PK\x03\x04" or flags!=item.flag_bits or codec!=item.compress_type or len(expected_name)!=name_bytes
            or extra>4096 or (not flags&8 and (head_crc,head_compressed,head_raw)!=(item.CRC,item.compress_size,item.file_size))):
        raise ValueError("local ZIP header mismatches reviewed central member")
    name_at=offset+HEAD.size
    actual,_ = fetch(archive.url,archive.size,start=name_at,stop=name_at+name_bytes-1,expected_etag=archive.etag)
    if actual != expected_name:
        raise ValueError("local ZIP filename mismatches reviewed central member")
    begin = name_at + name_bytes + extra
    end = begin + item.compress_size
    if end > archive.metadata["directory_offset"]:
        raise ValueError("requested member exceeds reviewed archive support")
    target.parent.mkdir(parents=True,exist_ok=True)
    begun=time.monotonic()
    checksum,crc,size=sha256(),0,0
    decoder = zlib.decompressobj(-15) if codec==ZIP_DEFLATED else None
    with NamedTemporaryFile(dir=target.parent,prefix=target.name+".",suffix=".pending") as temporary:
        for at in range(begin,end,chunk_bytes):
            chunk,_ = fetch(archive.url,archive.size,start=at,stop=min(end,at+chunk_bytes)-1,expected_etag=archive.etag)
            body = chunk if decoder is None else decoder.decompress(chunk,item.file_size-size+1)
            size += len(body)
            if size>item.file_size or (decoder and (decoder.unused_data or decoder.unconsumed_tail)):
                raise ValueError("archive expansion exceeds planned data shape")
            checksum.update(body)
            crc=zlib.crc32(body,crc)
            temporary.write(body)
            if item.file_size > 64*1024**2 and ((at-begin)//chunk_bytes)%8==7:
                print(f"{target.name} {size}/{item.file_size} native bytes",flush=True)
        if size!=item.file_size or crc!=item.CRC or (decoder and not decoder.eof):
            raise ValueError("native expanded size or ZIP CRC mismatch")
        temporary.flush()
        # Atomically publish a verified local hard link; the temporary name is cleaned on close.
        staged=Path(temporary.name).with_suffix(".verified")
        staged.hardlink_to(temporary.name)
        staged.replace(target)
    return dict(raw_bytes=size, wire_bytes=item.compress_size, crc32=f"{crc:08x}",sha256=checksum.hexdigest(),
                member_name_sha256=sha256(expected_name).hexdigest(), range=[begin,end-1],
                seconds=round(time.monotonic()-begun,4))


def member(archives, entries, subject, role, data_root, receipt_dir, chunk_bytes):
    mod,item=entries[subject][role]
    target=data_root/subject/native.native_filename(subject,role)
    path=receipt_dir/subject/(role+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        result=json.loads(path.read_text())
        if (result["raw_bytes"]==item.file_size and result["wire_bytes"]==item.compress_size
                and result["crc32"]==f"{item.CRC:08x}" and result["archive_directory_sha256"]==archives[mod].metadata["directory_sha256"]
                and target.is_file() and target.stat().st_size==item.file_size and file_sha256(target)==result["sha256"]):
            return result
        raise ValueError("existing native member receipt differs from verified source")
    result=chunked_member(archives[mod],item,target,chunk_bytes)
    result.update(archive=mod,archive_directory_sha256=archives[mod].metadata["directory_sha256"])
    write_atomic(path,result)
    return result


def run(workers):
    cfg=native.contract()
    maximum=cfg["caps"]["workers_max"]
    if not 1<=workers<=maximum<=4 or cfg["caps"]["range_chunk_bytes"]!=8388608:
        raise ValueError("unexpected public member download resources")
    out=native.OUTPUT
    data=native.PROJECT/cfg["root"]
    identity=dict(source_contract_sha256=file_sha256(native.CONTRACT),
                  acquisition_implementation_sha256=file_sha256(__file__),native_loader_sha256=file_sha256(native.__file__))
    with owner_lock(out):
        resolved=out/"resolved.json"
        if resolved.is_file() and json.loads(resolved.read_text())["identity"]!=identity:
            raise ValueError("DLR fetch source changed after scope freeze")
        write_atomic(resolved,dict(identity=identity,config=cfg,workers=workers,last_started_utc=utc_now()))
        output=out/"source_manifest.json"
        if output.is_file():
            return
        archives, entries=planned_archives(cfg)
        receipt_dir=out/"receipts"
        chunk=cfg["caps"]["range_chunk_bytes"]
        metadata, excluded = {}, {"02":{"reason":"independent_EEG_metadata_no_shared_S2"}}

        def qualify(subject):
            receipts={role:member(archives,entries,subject,role,data,receipt_dir,chunk) for role in native.ROLES[:-1]}
            try:
                qc=native.qualify_subject(data/subject,subject,entries[subject]["eeg"][1].file_size)
            except (ValueError,KeyError,UnicodeError,OSError) as problem:
                return subject,None,{"reason":str(problem),"stage":"native_metadata","members":receipts}
            return subject,dict(members=receipts,qualification=qc),None

        def qualify_all(pool):
            futures={pool.submit(qualify,subject):subject for subject in native.CANDIDATES}
            started=time.monotonic()
            for job in as_completed(futures):
                subject=futures[job]
                s,ok,failure=job.result()
                if subject!=s:
                    raise ValueError("metadata worker identity changed")
                if ok:
                    q=ok["qualification"]
                    metadata[subject]=ok
                    print(f"{subject} eligible with {len(q['alignment']['events'])} shared S2; independent held S8 max residual "
                          f"{q['alignment']['held_s8_max_abs_residual_s']:.5f} s",flush=True)
                else:
                    excluded[subject]=failure
                    # All detailed header-derived identifiers remain local in source receipts.
                    print(f"{subject} metadata qualification failed: {failure['reason']}",flush=True)
            return time.monotonic()-started

        with ThreadPoolExecutor(max_workers=workers) as pool:
            elapsed=qualify_all(pool)
            planned_native = sum(entries[subject]["eeg"][1].compress_size for subject in metadata)
            eligibility = dict(status="qualified_metadata",metadata_seconds=elapsed,eligible=sorted(metadata),
                               failed=sorted(excluded),planned_eeg_wire_bytes=planned_native,
                               finished_utc=utc_now(),records=metadata,exclusions=excluded)
            write_atomic(out/"eligibility.json",eligibility)
            if not metadata:
                raise ValueError("no DLR participants qualified before EEG waveform access")
            print(f"Qualified {len(metadata)}/{len(entries)} candidate records before binary EEG reads; "
                  f"{planned_native} planned EEG wire bytes in {elapsed:.1f} s",flush=True)
            futures={pool.submit(member,archives,entries,subject,"eeg",data,receipt_dir,chunk):subject for subject in sorted(metadata)}
            signals_start=time.monotonic()
            for job in as_completed(futures):
                subject=futures[job]
                receipt=job.result()
                metadata[subject]["members"]["eeg"]=receipt
                metadata[subject]["status"]="completed"
                print(f"{subject} exact native EEG CRC/SHA verified in {receipt['seconds']:.1f} s",flush=True)
        records={s:metadata[s] for s in sorted(metadata)}
        summary=dict(status="completed",schema=native.SCHEMA,split="train",dataset=native.DATASET,
                     **identity,directory_sha256=cfg["directory_sha256"],publication=dict(doi=cfg["deposition_doi"],
                         article=cfg["article_doi"],license=cfg["license"]),
                     cohort=sorted(records),candidate_people=list(native.CANDIDATES),exclusions=excluded,records=records,
                     metadata_seconds=elapsed,eeg_seconds=time.monotonic()-signals_start,completed_utc=utc_now())
        write_atomic(output,summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args().workers)
