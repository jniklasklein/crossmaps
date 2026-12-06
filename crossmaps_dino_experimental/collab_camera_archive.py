"""Lossless, display-only capture of source-local ownership; never consumed by matching.

The laptop perception worker passes an immutable SharedProjection in-process.
Only retained keyframes are compressed. No ROS/DDS/adaptor packet is changed.
"""
import json
import math
import struct
import zipfile
import zlib

import numpy as np

MAX_PACKET=192*1024            # includes binding and ID dictionaries
MAX_HEADER=16*1024
MAGIC=b'CMO1'
FIELD='camera_ownership'
STATUS='camera_ownership_status'
EXACT='capture_owners_v1'


def _capture(frame):
    from collab_shared_projection import MAX_PIXELS,projection_step
    rgb=np.asarray(frame['rgb'])
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or not rgb.size:raise ValueError('Invalid RGB')
    step=projection_step(rgb.shape[:2])
    rgb=np.ascontiguousarray(rgb[::step,::step])
    if rgb.shape[0]*rgb.shape[1]>MAX_PIXELS:raise ValueError('Preview exceeds pixel limit')
    return rgb,[str(frame['robot_id']),str(frame['session_id']),int(frame.get('rgb_stamp_ns') or frame['stamp_ns']),
                *rgb.shape[:2],zlib.crc32(memoryview(rgb))]


def _ids(native,masks):
    if (not isinstance(native,(tuple,list)) or len(native)>256 or not isinstance(masks,(tuple,list)) or len(masks)>32 or
        any(not isinstance(i,str) or not i or len(i)>100 for i in (*native,*masks)) or len(set(native))!=len(native)
        or len(set(masks))!=len(masks) or any(not i.startswith(('mask:','floor:','wall:')) and
            i!='__unretained_mask_ownership__' for i in masks)):raise ValueError('Unusable source-local dictionary')


def encode(frame,projection):
    from collab_shared_projection import SharedProjection,_mask_dtype
    if not isinstance(projection,SharedProjection):return None,'no_capture_raster'
    try:
        rgb,signature=_capture(frame)
        if ([projection.robot_id,projection.session_id,projection.stamp_ns]!=signature[:3] or
            not np.array_equal(rgb,projection.bgr) or projection.owners.shape!=rgb.shape[:2] or
            projection.owners.dtype!=np.int32):return None,'capture_mismatch'
        ids,masks=projection.local_ids,projection.mask_ids;_ids(ids,masks)
        if ids and (projection.owners.max()>len(ids) or projection.owners.min() < -1-len(ids)):
            return None,'owner_dictionary_mismatch'
        if bool(masks)!=(projection.mask_owners is not None):return None,'mask_dictionary_mismatch'
        header=json.dumps([signature,ids,masks],separators=(',',':')).encode()
        if len(header)>MAX_HEADER:return None,'raster_too_large'
        chunks=[np.asarray(projection.owners,dtype='<i4',order='C')]
        if masks:
            bits=projection.mask_owners
            if (bits.shape!=rgb.shape[:2] or bits.dtype!=_mask_dtype(len(masks)) or
                int(bits.max())>=1<<len(masks)):return None,'invalid_mask_bits'
            chunks.append(np.ascontiguousarray(bits.astype(bits.dtype.newbyteorder('<'),copy=False)))
        out=bytearray(MAGIC+struct.pack('!H',len(header))+header);packer=zlib.compressobj(3)
        for arr in chunks:
            view=memoryview(arr).cast('B')
            for j in range(0,len(view),32768):
                out.extend(packer.compress(view[j:j+32768]))
                if len(out)>MAX_PACKET:return None,'raster_too_large'
        out.extend(packer.flush())
        if len(out)>MAX_PACKET:return None,'raster_too_large'
        return bytes(out),EXACT
    except (KeyError,TypeError,OverflowError,ValueError,zlib.error):return None,'invalid_capture_raster'


def decode(frame,receipt):
    from collab_shared_projection import SharedProjection,_mask_dtype
    blob=frame.get(FIELD)
    if not isinstance(blob,bytes) or not 6<len(blob)<=MAX_PACKET or not blob.startswith(MAGIC):return None
    try:
        size=struct.unpack('!H',blob[4:6])[0]
        if not 0<size<=MAX_HEADER or size+6>=len(blob):return None
        saved,ids,masks=json.loads(blob[6:6+size]);_ids(ids,masks)
        rgb,signature=_capture(frame)
        if saved!=signature:return None
        shape=rgb.shape[:2];n=math.prod(shape);dt=np.dtype(_mask_dtype(len(masks))).newbyteorder('<')
        need=n*(4+(dt.itemsize if masks else 0));reader=zlib.decompressobj()
        raw=reader.decompress(blob[6+size:],need+1)
        if len(raw)!=need or not reader.eof or reader.unused_data or reader.unconsumed_tail:return None
        owners=np.frombuffer(raw,'<i4',n).reshape(shape)
        if ids and (owners.max()>len(ids) or owners.min() < -len(ids)-1):return None
        bits=np.frombuffer(raw,dt,n,n*4).reshape(shape) if masks else None
        if bits is not None and int(bits.max())>=1<<len(masks):return None
        # All three arrays must stay immutable like a live projection.
        bgr=np.frombuffer(rgb.tobytes(),np.uint8).reshape(rgb.shape)
        return SharedProjection(*signature[:3],float(receipt),bgr,owners,tuple(ids),bits,tuple(masks),EXACT)
    except (KeyError,TypeError,ValueError,OverflowError,RecursionError,zlib.error):return None


def load_archive(frame,npz):
    """Read bounded NPY-as-bytes without allowing its header to allocate an arbitrary array."""
    name=FIELD+'.npy'
    if name not in npz.zip.namelist():return
    size=npz.zip.getinfo(name).file_size
    if not 0<size<=MAX_PACKET+256:return
    try:
        with npz.zip.open(name) as source:
            if np.lib.format.read_magic(source)!=(1,0):return
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(source,max_header_size=160)
            if (len(shape)!=1 or not 0<shape[0]<=MAX_PACKET or fortran or dtype!=np.uint8 or
                shape[0]+source.tell()!=size):return
            frame[FIELD]=source.read(shape[0])
    except (EOFError,OSError,TypeError,ValueError,zipfile.BadZipFile,zlib.error):return
