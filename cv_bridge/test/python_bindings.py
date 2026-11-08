import cv_bridge
import numpy as np
import pytest
from sensor_msgs.msg import Image


def test_cvtColorForDisplay():
    # convert label image to display
    label = np.zeros((480, 640), dtype=np.int32)
    height, width = label.shape[:2]
    label_value = 0
    grid_num_y, grid_num_x = 3, 4
    for grid_row in range(grid_num_y):
        grid_size_y = height // grid_num_y
        min_y = grid_size_y * grid_row
        max_y = min_y + grid_size_y
        for grid_col in range(grid_num_x):
            grid_size_x = width // grid_num_x
            min_x = grid_size_x * grid_col
            max_x = min_x + grid_size_x
            label[min_y:max_y, min_x:max_x] = label_value
            label_value += 1
    label_viz = cv_bridge.cvtColorForDisplay(label, '32SC1', 'bgr8')
    assert label_viz.dtype == np.uint8
    assert label_viz.min() == 0
    assert label_viz.max() == 255

    # Check that mono8 conversion returns the right shape.
    bridge = cv_bridge.CvBridge()
    mono = np.random.random((100, 100)) * 255
    mono = mono.astype(np.uint8)

    input_msg = bridge.cv2_to_imgmsg(mono, encoding='mono8')
    output = bridge.imgmsg_to_cv2(input_msg, desired_encoding='mono8')
    assert output.shape == (100, 100)


@pytest.mark.parametrize('encoding,channels', [('mono16', 1), ('bgr16', 3), ('16UC4', 4)])
@pytest.mark.parametrize('padding_pixels', [0, 2])
def test_bigendian_to_native(encoding, channels, padding_pixels):
    shape = (3, 5) + ((channels,) if channels > 1 else ())
    expected = (np.arange(np.prod(shape)) * 1000 + 3).reshape(shape).astype(np.uint16)
    step = (5 + padding_pixels) * 2 * channels
    message = Image(height=3, width=5, step=step, encoding=encoding,
                    is_bigendian=True, data=bytes(3 * step))
    for row in range(3):
        payload = expected[row].astype('>u2').tobytes()
        memoryview(message.data)[row * step:row * step + len(payload)] = payload
    image = cv_bridge.CvBridge().imgmsg_to_cv2(message)
    np.testing.assert_array_equal(image, expected)
    assert image.dtype.isnative
