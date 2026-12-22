from __future__ import division, print_function, absolute_import

import gc
import os
import shutil
from types import SimpleNamespace
import pytest
import numpy as np
import numpy.ma as ma
from pprint import pprint
from numpy.testing import assert_array_equal, assert_equal

import rawpy
import rawpy.enhance
import imageio.v3 as iio
from rawpy.enhance import _repair_bad_pixels_bayer2x2,\
    _repair_bad_pixels_generic, find_bad_pixels

thisDir = os.path.dirname(__file__)

_x3f_supported = rawpy.flags is not None and rawpy.flags.get("X3FTOOLS", False)

def _open_x3f():
    """Open X3F test file, skip test if format not supported by this LibRaw build."""
    if not _x3f_supported:
        pytest.skip("X3F format not supported by this LibRaw build")
    return rawpy.imread(raw4TestPath)

# Nikon D3S
rawTestPath = os.path.join(thisDir, 'iss030e122639.NEF')
badPixelsTestPath = os.path.join(thisDir, 'bad_pixels.gz')

# Nikon D4
raw2TestPath = os.path.join(thisDir, 'iss042e297200.NEF')

# Canon EOS 5D Mark 2
raw3TestPath = os.path.join(thisDir, 'RAW_CANON_5DMARK2_PREPROD.CR2')

# Sigma SD9 (Foveon)
raw4TestPath = os.path.join(thisDir, 'RAW_SIGMA_SD9_SRGB.X3F')

# Canon 40D in sRAW format with 4 channels
raw5TestPath = os.path.join(thisDir, 'RAW_CANON_40D_SRAW_V103.CR2')

# Kodak DC50 with special characters in filename
raw6TestPath = os.path.join(thisDir, 'RAW_KODAK_DC50_é.KDC')

# CR2 file with corrupted data
raw7TestPath = os.path.join(thisDir, 'M0054341_01_00005.cr2')

def testVersion():
    print('using libraw', rawpy.libraw_version)
    pprint(rawpy.flags)
    for d in rawpy.DemosaicAlgorithm:
        print(d.name, 'NOT' if d.isSupported is False 
                      else 'possibly' if d.isSupported is None else '', 'supported')

def testFileOpenAndPostProcess():
    raw = rawpy.imread(rawTestPath)
    assert_array_equal(raw.raw_image.shape, [2844, 4288])
        
    rgb = raw.postprocess(no_auto_bright=True, user_wb=raw.daylight_whitebalance)
    assert_array_equal(rgb.shape, [2844, 4284, 3])
    print_stats(rgb)
    iio.imwrite('test_8daylight.tiff', rgb)
 
    print('daylight white balance multipliers:', raw.daylight_whitebalance)
     
    rgb = raw.postprocess(no_auto_bright=True, user_wb=raw.daylight_whitebalance)
    print_stats(rgb)
    iio.imwrite('test_8daylight2.tiff', rgb)
 
    rgb = raw.postprocess(no_auto_bright=True, user_wb=raw.daylight_whitebalance,
                          output_bps=16)
    print_stats(rgb)
    iio.imwrite('test_16daylight.tiff', rgb)
     
    # linear images are more useful for science (=no gamma correction)
    # see http://www.mit.edu/~kimo/blog/linear.html
    rgb = raw.postprocess(no_auto_bright=True, user_wb=raw.daylight_whitebalance,
                          gamma=(1,1), output_bps=16)
    print_stats(rgb)
    iio.imwrite('test_16daylight_linear.tiff', rgb)

def testFoveonFileOpenAndPostProcess():
    raw = _open_x3f()
    
    assert_array_equal(raw.raw_image.shape, [1531, 2304, 3])
    iio.imwrite('test_foveon_raw.tiff', raw.raw_image)
        
    rgb = raw.postprocess()
    assert_array_equal(rgb.shape, [1510, 2266, 3])
    print_stats(rgb)
    iio.imwrite('test_foveon.tiff', rgb)

def testSRawFileOpenAndPostProcess():
    raw = rawpy.imread(raw5TestPath)
    
    assert_array_equal(raw.raw_image.shape, [1296, 1944, 4])
    assert_equal(raw.raw_image[:,:,3].max(), 0)
    iio.imwrite('test_sraw_raw.tiff', raw.raw_image[:,:,:3])
        
    rgb = raw.postprocess()
    assert_array_equal(rgb.shape, [1296, 1944, 3])
    print_stats(rgb)
    iio.imwrite('test_sraw.tiff', rgb)

def testFileOpenWithNonAsciiCharacters():
    raw = rawpy.imread(raw6TestPath)

def testBufferOpen():
    with open(rawTestPath, 'rb') as rawfile:
        with rawpy.imread(rawfile) as raw:
            assert_array_equal(raw.raw_image.shape, [2844, 4288])
            rgb = raw.postprocess()
    print_stats(rgb)
    iio.imwrite('test_buffer.tiff', rgb)

def testContextManager():
    with rawpy.imread(rawTestPath) as raw:
        assert_array_equal(raw.raw_image.shape, [2844, 4288])

def testManualClose():
    raw = rawpy.imread(rawTestPath)
    assert_array_equal(raw.raw_image.shape, [2844, 4288])
    raw.close()
    
def testWindowsFileLockRelease():
    # see https://github.com/neothemachine/rawpy/issues/10
    # we make a copy of the raw file which we will later remove
    copyPath = rawTestPath + '-copy'
    shutil.copyfile(rawTestPath, copyPath)
    with rawpy.imread(copyPath) as raw:
        rgb = raw.postprocess()
    assert_array_equal(rgb.shape, [2844, 4284, 3])
    print_stats(rgb)
    # if the following does not throw an exception on Windows,
    # then the file is not locked anymore, which is how it should be
    os.remove(copyPath)
    
    # we test the same using .close() instead of a context manager
    shutil.copyfile(rawTestPath, copyPath)
    raw = rawpy.imread(copyPath)
    rgb = raw.postprocess()
    raw.close()
    os.remove(copyPath)
    assert_array_equal(rgb.shape, [2844, 4284, 3])

def testThumbExtractJPEG():
    with rawpy.imread(rawTestPath) as raw:
        thumb = raw.extract_thumb()
    assert thumb.format == rawpy.ThumbFormat.JPEG
    assert isinstance(thumb.data, bytes)
    img = iio.imread(thumb.data)
    assert_array_equal(img.shape, [2832, 4256, 3])

def testThumbExtractBitmap():
    with _open_x3f() as raw:
        thumb = raw.extract_thumb()
    assert thumb.format == rawpy.ThumbFormat.BITMAP
    assert isinstance(thumb.data, np.ndarray)
    assert_array_equal(thumb.data.shape, [378, 567, 3])

def testProperties():
    raw = rawpy.imread(rawTestPath)
    
    print('black_level_per_channel:', raw.black_level_per_channel)
    print('color_matrix:', raw.color_matrix)
    print('rgb_xyz_matrix:', raw.rgb_xyz_matrix)
    print('tone_curve:', raw.tone_curve)
    
    assert_array_equal(raw.black_level_per_channel, [0,0,0,0])
    
    # older versions have zeros at the end, was probably a bug
    if rawpy.libraw_version >= (0,16):
        assert_array_equal(raw.tone_curve, np.arange(65536))

def testToneCurveKeepsRawPyAlive():
    # tone_curve is a view into memory owned by the RawPy instance,
    # so the array must keep the instance alive (like raw_image does).
    raw = rawpy.imread(rawTestPath)
    curve = raw.tone_curve
    assert curve.base is raw
    expected = curve.copy()
    del raw
    gc.collect()
    assert_array_equal(curve, expected)

def testBayerPattern():
    expected_desc = b'RGBG' # libraw hard-codes this and varies the color indices only
    
    for path in [rawTestPath, raw2TestPath]:
        raw = rawpy.imread(path)
        assert_equal(raw.color_desc, expected_desc)
        assert raw.raw_pattern is not None
        assert_array_equal(raw.raw_pattern, np.array([[0,1],[3,2]], dtype=np.uint8))

    raw = rawpy.imread(raw3TestPath)
    assert_equal(raw.color_desc, expected_desc)
    assert raw.raw_pattern is not None
    assert_array_equal(raw.raw_pattern, np.array([[3,2],[0,1]], dtype=np.uint8))

def testAutoWhiteBalance():
    # Test that auto_whitebalance returns None before postprocessing
    raw = rawpy.imread(rawTestPath)
    assert_equal(raw.auto_whitebalance, None)
    
    # Test that auto_whitebalance returns coefficients after postprocessing with use_auto_wb
    rgb = raw.postprocess(use_auto_wb=True, no_auto_bright=True)
    auto_wb = raw.auto_whitebalance
    assert auto_wb is not None
    assert_equal(len(auto_wb), 4)
    # All coefficients should be positive
    assert all(c > 0 for c in auto_wb)
    
    # Test with use_camera_wb
    raw = rawpy.imread(rawTestPath)
    rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True)
    camera_wb = raw.auto_whitebalance
    assert camera_wb is not None
    assert_equal(len(camera_wb), 4)
    
    # Test with custom user_wb
    # LibRaw should use the provided coefficients, though they may be normalized
    custom_wb = [2.0, 1.0, 1.5, 1.0]
    raw = rawpy.imread(rawTestPath)
    rgb = raw.postprocess(user_wb=custom_wb, no_auto_bright=True)
    used_wb = raw.auto_whitebalance
    assert used_wb is not None
    # Check that the coefficients are proportional to the custom values
    # (LibRaw may normalize them, so we check the relative ratios)
    norm_custom = [c / custom_wb[1] for c in custom_wb]
    norm_used = [c / used_wb[1] for c in used_wb]
    np.testing.assert_allclose(norm_used, norm_custom, rtol=1e-5)


def testBadPixelRepair():
    def getColorNeighbors(raw, y, x):
        # 5x5 area around coordinate masked by color of coordinate
        raw_colors = raw.raw_colors_visible
        raw_color = raw_colors[y, x]
        masked: ma.MaskedArray = ma.masked_array(raw.raw_image_visible, raw_colors!=raw_color)
        return masked[y-2:y+3,x-2:x+3].copy()
    
    bad_pixels = np.loadtxt(badPixelsTestPath, int)
    i = 60
    y, x = bad_pixels[i,0], bad_pixels[i,1]
    
    for useOpenCV in [False,True]:
        if useOpenCV:
            if rawpy.enhance.cv2 is None:
                print('OpenCV not available, skipping subtest')
                continue
            print('testing with OpenCV')
        else:
            print('testing without OpenCV')
            oldCv = rawpy.enhance.cv2
            rawpy.enhance.cv2 = None
            
        for repair in [_repair_bad_pixels_generic, _repair_bad_pixels_bayer2x2]:
            print('testing ' + repair.__name__)
            raw = rawpy.imread(rawTestPath)
            
            before = getColorNeighbors(raw, y, x)
            repair(raw, bad_pixels, method='median')
            after = getColorNeighbors(raw, y, x)
        
            print(before)
            print(after)
        
            # check that the repaired value is the median of the 5x5 neighbors
            assert_equal(int(ma.median(before)), raw.raw_image_visible[y,x],
                         'median wrong for ' + repair.__name__)
        if not useOpenCV:
            rawpy.enhance.cv2 = oldCv

def testVisibleSize():
    for path in [rawTestPath, raw2TestPath]:
        print('testing', path)
        raw = rawpy.imread(path)
        s = raw.sizes
        print(s)
        h,w = raw.raw_image_visible.shape
        assert_equal(h, s.height)
        assert_equal(w, s.width)
        h,w = raw.raw_colors_visible.shape
        assert_equal(h, s.height)
        assert_equal(w, s.width)
        
def testCropSizeNikon():
    with rawpy.imread(rawTestPath) as raw:
        s = raw.sizes
        assert_equal(s.crop_left_margin, 0)
        assert_equal(s.crop_top_margin, 0)
        assert_equal(s.crop_width, 0)
        assert_equal(s.crop_height, 0)

def testCropSizeCanon():
    with rawpy.imread(raw3TestPath) as raw:
        s = raw.sizes
        assert_equal(s.crop_left_margin, 168)
        assert_equal(s.crop_top_margin, 56)
        assert_equal(s.crop_width, 5616)
        assert_equal(s.crop_height, 3744)

def testCropSizeSigma():
    with _open_x3f() as raw:
        s = raw.sizes
        assert_equal(s.crop_left_margin, 0)
        assert_equal(s.crop_top_margin, 0)
        assert_equal(s.crop_width, 0)
        assert_equal(s.crop_height, 0)

def testCropSizeKodak():
    with rawpy.imread(raw6TestPath) as raw:
        s = raw.sizes
        assert_equal(s.crop_left_margin, 0)
        assert_equal(s.crop_top_margin, 0)
        assert_equal(s.crop_width, 0)
        assert_equal(s.crop_height, 0)

def testHalfSizeParameter():
    raw = rawpy.imread(rawTestPath)
    s = raw.sizes
    rgb = raw.postprocess(half_size=True)
    assert_equal(rgb.shape[0], s.height//2)
    assert_equal(rgb.shape[1], s.width//2)
    
def testHighlightModeParameter():
    raw = rawpy.imread(rawTestPath)
    raw.postprocess(highlight_mode=1)
    raw.postprocess(highlight_mode=rawpy.HighlightMode.Blend)
    raw.postprocess(highlight_mode=rawpy.HighlightMode.Reconstruct(3))

def testFindBadPixelsNikonD4():
    # crashed with "AssertionError: horizontal margins are not symmetric"
    find_bad_pixels([raw2TestPath])

def _stubImread(monkeypatch, *frames):
    # rawpy.imread(i) returns a Bayer image with the pixel values frames[i]
    def imread(i):
        return SimpleNamespace(raw_type=rawpy.RawType.Flat,
                               raw_pattern=np.array([[0,1],[3,2]]),
                               sizes=SimpleNamespace(width=frames[i].shape[1]),
                               raw_image_visible=frames[i])
    monkeypatch.setattr(rawpy, 'imread', imread)
    return range(len(frames))

# background level, pixels that differ from it, expected hot and dead pixels
@pytest.mark.parametrize('level, values, hot, dead', [
    # threshold is 4095//150 = 27, a pixel 27 below the median is good
    (1000, {(4,4): 973, (6,9): 4095, (11,2): 972}, [(6,9)], [(11,2)]),
    # median below the threshold
    (10, {(6,9): 4095, (11,2): 0}, [(6,9)], []),
    # median plus threshold above the uint16 range
    (65535, {(11,2): 0}, [], [(11,2)]),
])
def testFindBadPixelsThreshold(monkeypatch, level, values, hot, dead):
    img = np.full((16,20), level, np.uint16)
    for yx, value in values.items():
        img[yx] = value
    paths = _stubImread(monkeypatch, img)
    def found(**kwargs):
        return sorted(map(tuple, find_bad_pixels(paths, **kwargs).tolist()))
    assert found(find_dead=False) == hot
    assert found(find_hot=False) == dead
    assert found() == sorted(hot + dead)

@pytest.mark.parametrize('count', [1, 2])
def testFindBadPixelsNoneFound(monkeypatch, count):
    img = np.full((16,20), 1000, np.uint16)
    paths = _stubImread(monkeypatch, *[img] * count)
    assert_equal(find_bad_pixels(paths).shape, (0,2))

def testNikonD4Size():
    if rawpy.libraw_version < (0,15):
        # older libraw/dcraw versions don't support D4 fully
        return
    raw = rawpy.imread(raw2TestPath)
    s = raw.sizes
    assert_equal(s.width, 4940)
    assert_equal(s.height, 3292)
    assert_equal(s.top_margin, 0)
    assert_equal(s.left_margin, 2)
    
def testSegfaultBug():
    # https://github.com/neothemachine/rawpy/issues/7
    im = rawpy.imread(rawTestPath).raw_image
    assert_array_equal(im.shape, [2844, 4288])
    print(im)

def testLibRawFileUnsupportedError():
    with pytest.raises(rawpy.LibRawFileUnsupportedError):
        rawpy.imread(os.path.join(thisDir, 'README.txt'))

def testLibRawOutOfOrderCallError():
    with pytest.raises(rawpy.LibRawOutOfOrderCallError):
        raw = rawpy.RawPy()
        raw.unpack()

def testThumbAfterUnpackFromFileObject():
    # LibRaw reads the thumbnail from the buffer passed to open_buffer(),
    # so the buffer must stay alive after unpack().
    with rawpy.imread(rawTestPath) as raw:
        expected = raw.extract_thumb().data
    with open(rawTestPath, 'rb') as f:
        raw = rawpy.imread(f)
    with raw:
        raw.postprocess()
        # reuse freed memory, if any
        junk = [bytes(len(expected) + i) for i in range(8)]
        thumb = raw.extract_thumb()
    assert thumb.format == rawpy.ThumbFormat.JPEG
    assert thumb.data == expected

def testThumbAfterFailedOpenFile():
    # A failed open_file() leaves the previous open_buffer() datastream
    # in place, so its buffer must not be released.
    with rawpy.imread(rawTestPath) as raw:
        expected = raw.extract_thumb().data
    with open(rawTestPath, 'rb') as f:
        raw = rawpy.imread(f)
    with raw:
        with pytest.raises(rawpy.LibRawIOError):
            raw.open_file('nonexistent.nef')
        junk = [bytes(len(expected) + i) for i in range(8)]
        thumb = raw.extract_thumb()
    assert thumb.data == expected

def testCorruptFile():
    im = rawpy.imread(raw7TestPath)
    with pytest.raises(rawpy.LibRawDataError):
        im.postprocess()
    with pytest.raises(rawpy.LibRawDataError):
        im.extract_thumb()

def testOpenNonExistentFile():
    with pytest.raises(rawpy.LibRawIOError):
        with rawpy.imread("nonexistent.nef") as f:
            pass

def testOtherProperties():
    raw = rawpy.imread(raw3TestPath)
    other = raw.other
    assert other is not None

def testLensProperties():
    raw = rawpy.imread(raw3TestPath)
    lens = raw.lens
    assert lens is not None

def testRawValueOutOfBounds():
    raw = rawpy.imread(rawTestPath)
    s = raw.sizes
    assert raw.raw_value(s.raw_height - 1, s.raw_width - 1) == raw.raw_image[-1, -1]
    assert raw.raw_value_visible(s.height - 1, s.width - 1) == raw.raw_image_visible[-1, -1]
    for row, col in [(-1, 0), (0, -1), (s.raw_height, 0), (0, s.raw_width), (100000, 0)]:
        with pytest.raises(IndexError):
            raw.raw_value(row, col)
    for row, col in [(-1, 0), (0, -1), (s.height, 0), (0, s.width), (100000, 0)]:
        with pytest.raises(IndexError):
            raw.raw_value_visible(row, col)

def print_stats(rgb):
    print(rgb.dtype, 
          np.min(rgb, axis=(0,1)), np.max(rgb, axis=(0,1)), # range for each channel
          [len(np.unique(rgb[:,:,0])), len(np.unique(rgb[:,:,1])), len(np.unique(rgb[:,:,2]))], # unique values
          np.sum(rgb==np.iinfo(rgb.dtype).max, axis=(0,1))) # number of saturated pixels
        
if __name__ == '__main__':
    testVersion()
    #testFileOpenAndPostProcess()
    #testBadPixelRepair()
    testFindBadPixelsNikonD4()
    testCorruptFile()
