# Car Detection and Tracking

A YOLO network finds the cars in a video. I trained it on my own set of car images. A C++ program built on OpenCV then follows each car from frame to frame.

[More projects](https://ibrahim-albool.github.io)

## How it works

1. **Detection.** The network is YOLOv3-tiny with one class, cars. It gives a box around each car.
2. **Tracking.** Each car is matched to the closest detection in the next frame, up to 250 pixels away. A car that is not seen for 50 frames is dropped.

The tracking step is the function `correlateCarsAndPoints()`. In this version, the call to it inside `trackCars()` is commented out. Uncomment it to turn the tracking on.

## Running it

You need OpenCV.

```bash
sh cpp_compile.sh

# A video
./car_tracking_yolo --video=run.mp4

# One image
./car_tracking_yolo --image=cars.jpg
```

The result is saved next to the input file.

## Files

| Path | What it does |
|---|---|
| `car_tracking_yolo.cpp` | Detection, tracking and drawing |
| `car.cpp`, `car.h` | One tracked car |
| `model/` | The trained network |

## Credits

The detection part is adapted from the OpenCV YOLO example by [BigVision](https://github.com/spmallick/learnopencv).
