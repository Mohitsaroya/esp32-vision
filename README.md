# ESP32 Camera Depth Viewer

This project streams JPEG frames from an ESP32-CAM-compatible board to a
Python application for object detection, pose estimation, movement tracking,
and depth estimation.

## Firmware

### Hardware and software requirements

- AI-Thinker-style ESP32-CAM module with PSRAM, mounted on an ESP32-CAM-MB
  programmer board. The firmware's camera pin mapping in
  [`camera.c`](<ESP32 Firmware/main/camera.c>) matches the common AI-Thinker
  ESP32-CAM layout; the MB board itself does not change that mapping. Check the
  camera module and sensor if using a different ESP32-CAM variant.
- Data-capable USB cable connected to the ESP32-CAM-MB. The MB provides the
  USB-to-serial interface, so a separate USB-to-UART adapter is not normally
  needed. Install its USB-serial driver if the board does not appear as a
  serial port (many versions use a CH340-family chip).
- Git is needed to clone the repositories. The ESP-IDF setup installs its own
  build tools and managed Python environment; the application uses its own
  virtual environment with Python 3.10 or newer (3.11 recommended), described
  in the Python section.
- A Wi-Fi network accessible to both the ESP32 and the computer running the
  Python application. The current firmware uses 2.4 GHz Wi-Fi.

### Install ESP-IDF

Install Espressif's official ESP-IDF framework and toolchain. This project was
built with ESP-IDF 6.1.0; use that version if possible.

- **Windows 10/11:** Install ESP-IDF 6.1 with the
  [Espressif Installation Manager (EIM)](https://dl.espressif.com/dl/eim/), as
  described in the
  [ESP-IDF 6.1 Windows setup guide](https://docs.espressif.com/projects/esp-idf/en/v6.1/esp32/get-started/windows-setup.html).
  Choose ESP-IDF v6.1 and the ESP32 target during installation. EIM installs
  the required compiler, Python environment, and flashing tools. For VS Code,
  install the
  [Espressif ESP-IDF extension](https://marketplace.visualstudio.com/items?itemName=espressif.esp-idf-extension),
  open the Command Palette with `Ctrl+Shift+P`, and run
  `ESP-IDF: Open ESP-IDF Terminal`. Alternatively, open the ESP-IDF 6.1
  PowerShell/Command Prompt installed by EIM. Check the installation with
  `idf.py --version`. The ESP-IDF environment includes `esptool`; a separate
  `pip install esptool` is not needed when flashing with `idf.py`.
- **Linux:** Follow the
  [official Linux setup guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/linux-setup.html).
  Install its prerequisites, then install the ESP32 toolchain with:

  ```sh
  mkdir -p ~/esp
  cd ~/esp
  git clone -b v6.1 --recursive https://github.com/espressif/esp-idf.git
  cd esp-idf
  ./install.sh esp32
  . ./export.sh
  ```

  Source `export.sh` again in each new terminal used for building.
- **macOS:** Follow the
  [official macOS setup guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/macos-setup.html).
  Install its prerequisites, then use the same commands as the Linux setup
  above. Source `export.sh` again in each new terminal used for building.

The official setup installs `idf.py`, the compiler, flashing utilities, and
the ESP-IDF Component Manager. The project manifest downloads the ESP32 camera
component automatically during its first build; there is no separate camera
library download.

On Windows, connect the ESP32-CAM-MB with a data-capable USB cable and open
Device Manager. Under **Ports (COM & LPT)**, find the new entry that appears
when the board is connected, such as a CP210x, CH340, or USB Serial Device.
Use its COM number in the flash command below. If no port appears, check
**Other devices** and **Universal Serial Bus controllers** for an entry with a
warning icon, then install the driver matching the board's USB-to-serial chip:
[Silicon Labs CP210x VCP driver](https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers)
or [WCH CH34x driver](https://www.wch-ic.com/downloads/CH341SER_EXE.html).
Disconnect and reconnect the board, then check Device Manager again.

The firmware project's [`CMakeLists.txt`](<ESP32 Firmware/CMakeLists.txt>) uses
`$ENV{IDF_PATH}/tools/cmake/project.cmake`, so `IDF_PATH` must point to the
ESP-IDF installation's root directory (the directory containing `tools`).
The ESP-IDF PowerShell/Command Prompt on Windows and the sourced `export.sh`
on Linux/macOS set this variable and the other build-tool paths for you. Check
it in the current terminal with:

**Windows PowerShell:**

```powershell
echo $env:IDF_PATH
```

**Linux/macOS:**

```sh
echo "$IDF_PATH"
```

If it is empty, activate the ESP-IDF environment before running `idf.py` or
CMake. For example, on Linux/macOS, source the `export.sh` belonging to the
installed ESP-IDF directory; do not edit the project's `CMakeLists.txt` to
hard-code a machine-specific path.

### Clone, configure, build, and flash

1. In an ESP-IDF terminal, clone this project and enter its folder:

   ```sh
   git clone <repository-url>
   cd depth
   cd "ESP32 Firmware"
   ```

2. From the `ESP32 Firmware` folder, copy
   [`main/local_config.h.example`](<ESP32 Firmware/main/local_config.h.example>)
   to `main/local_config.h`. In PowerShell, run
   `Copy-Item main\local_config.h.example main\local_config.h`; in Linux/macOS,
   run `cp main/local_config.h.example main/local_config.h`. Set
   `WIFI_SSID` and `WIFI_PASSWORD` in the copy.
3. Find the computer's IPv4 address on that same network and set
   `DEPTH_SERVER_IP` in `main/local_config.h` to that address. The Python
   receiver listens on port `5001`; set `DEPTH_SERVER_PORT` to the same port.
   The local configuration file contains both the Wi-Fi credentials and TCP
   endpoint and is ignored by Git.
4. Connect the ESP32-CAM-MB to the computer with a data-capable USB cable and
   note its COM port in Device Manager (Windows). If
   automatic download mode does not start, use the board's IO0/BOOT and reset
   buttons to enter flashing mode (or hold GPIO0 to GND while resetting).
5. From the `ESP32 Firmware` folder, configure the target and open the
   configuration menu. In `Component config` → `ESP PSRAM`, enable support for
   external SPI RAM. The firmware requires PSRAM for camera frames; if it is
   disabled, startup logs `PSRAM unavailable` and exits before Wi-Fi, camera,
   or image transmission starts. Also check `Serial flasher config` → `Flash size`
   matches your module (the tested board reports 4 MB). Save the configuration,
   then build and flash. Replace `COM5` with the serial port shown by your
   operating system:

   ```sh
   idf.py set-target esp32
   idf.py menuconfig
   idf.py build
   idf.py -p COM5 flash monitor
   ```

   On Linux/macOS, a serial port might look like `/dev/ttyUSB0` or
   `/dev/tty.SLAB_USBtoUART`. Press `Ctrl+]` to exit the serial monitor.

No `sdkconfig` is included in the repository. ESP-IDF creates a local
configuration when you configure the target and open `menuconfig`; it is
ignored by Git. ESP-IDF restores ignored build output and downloaded
`managed_components` during the next build.

## Python application

### Requirements

- Windows, Linux, or macOS computer; Python 3.10 or newer (Python 3.11
  recommended)
- Git
- Included model weight files in the `Python Application/weights` folder:
  `object_model.pt` (object detection, 365 classes), `pose_model.pt`, and
  `depth_model.pt`. `segmentation_model_general.pt` is needed only if
  `POSE_DEPTH_SOURCE` is set to `"segmentation"` in `config.py`.
- Additional model weights are included for experimentation, among them the
  custom face detector `face_model.pt` and fire and smoke detector
  `fire_model.pt`.
- A desktop session that can open an OpenCV video window
- ESP32-CAM firmware for network streaming, or a connected webcam for webcam
  mode
- Optional NVIDIA GPU for faster inference; CPU inference is supported

### Install Python and project packages

Install Python 3.11 from [python.org](https://www.python.org/downloads/) (on
Windows, enable the option to add Python to `PATH`). If you already cloned the
repository in the firmware section, use that same repository folder. Otherwise,
clone it once:

```sh
git clone <repository-url>
cd depth
```

From the repository root, create a virtual environment there, then activate
it. If your terminal is still in `ESP32 Firmware` from the firmware steps,
return to the repository root first with `cd ..`.

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
cd "Python Application"
```

If PowerShell prevents environment activation, use Command Prompt and run
`.venv\Scripts\activate.bat`, or follow Microsoft's execution-policy guidance.

**Linux/macOS:**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
cd "Python Application"
```

Upgrade pip, then install the application dependencies:

```sh
python -m pip install --upgrade pip
python -m pip install torch torchvision ultralytics opencv-python numpy dill
```

`dill` is included for loading serialized PyTorch checkpoints. Ultralytics
installs its supporting Python packages (including common image, YAML, and
scientific-computing dependencies) automatically. For an NVIDIA GPU, install
the PyTorch command appropriate for your operating system and CUDA version from
the [official PyTorch selector](https://pytorch.org/get-started/locally/) in
place of the generic `torch torchvision` install above. The app selects CUDA
when available and otherwise uses the CPU.

### Run the application

Run these commands from the `Python Application` folder. The application
looks for its model files in `Python Application/weights/` (`MODEL_DIR` in
`config.py`), so it also finds them when started from another folder.

The application can use the computer's webcam as a video source. This mode
does not require ESP32 hardware or firmware:

```sh
python depth.py webcam
```

This opens webcam index `0`. If you have more than one camera, change
`CAMERA_INDEX` in [`config.py`](<Python Application/config.py>).

To use the ESP32-CAM instead, make sure the computer and camera are on the same
local network. Start the Python receiver first:

```sh
python depth.py
```

It listens on `0.0.0.0:5001`; `0.0.0.0` means “listen on this computer's
network interfaces.” The ESP32 firmware needs the computer's actual local IPv4
address, not `0.0.0.0`:

- **Windows:** Run `ipconfig` in Command Prompt or PowerShell. Under the
  connected Wi-Fi adapter, use its **IPv4 Address** (for example,
  `192.168.1.25`).
- **Linux:** Run `ip -4 addr show` and find the `inet` address for the connected
  Wi-Fi interface.
- **macOS:** Run `ipconfig getifaddr en0` for the usual Wi-Fi interface.

Do not use `127.0.0.1` (loopback) or the router's public/WAN address. Put the
computer's local IPv4 address in `DEPTH_SERVER_IP` in
`ESP32 Firmware/main/local_config.h`, then rebuild and reflash the firmware.
Allow inbound TCP port `5001` through the computer's firewall on the private
network. If the router changes the computer's address, update the firmware
configuration again; a DHCP reservation can keep it stable.

Start the Python receiver, then power on or reset the ESP32-CAM. Until the
camera connects, the video window shows a waiting screen with the address it
is listening on. Once frames arrive, the terminal reports the connection and
the live view starts. If the camera disconnects (for example after a Wi-Fi
drop), the window returns to the waiting screen, and the stream resumes when
the camera reconnects, without restarting the application. Press `q` in the
window to stop, also while it is waiting.

### Command-line options

Add any of these words after `python depth.py`, in any order and in any
combination:

| Word | Effect |
|---|---|
| `webcam` | Use the computer's camera instead of waiting for the ESP32-CAM |
| `debug` | Show timing information in the video window and print periodic statistics in the terminal |
| `record` | Save the annotated video as an MP4 file in `recordings/` |
| `timelog` | Save one CSV row of timings per displayed frame in `logs/` |

Without `webcam`, the application waits for an ESP32 TCP connection. For
example:

```sh
python depth.py debug
python depth.py webcam debug
python depth.py record timelog
```

The `recordings/` and `logs/` folders are created inside the
`Python Application` folder, and each run writes a new file named after the
date and time, for example `logs/timing_20261217_173546.csv`. The recording's
frame rate is `RECORD_FPS` in `config.py`.

While the application runs, press `q` in the video window to stop it.

### Customize the application

The application is designed to be customized and extended. Start with
[`config.py`](<Python Application/config.py>) for common settings:

- Add, remove, or switch object-detection weights in `MODELS`.
- Tune each detector's confidence threshold (`conf`), input size (`imgsz`),
  class filter (`classes`), depth display (`show_depth`), confidence display
  (`show_conf`), box and depth smoothing (`smooth_alpha`), and inference
  frequency (`run_every`).
- Change `DEPTH_MODEL_PATH`, `POSE_MODEL_PATH`, or
  `SEGMENTATION_MODEL_PATH` to select compatible model weights. These are file
  names in the `weights` folder; an absolute path also works.
- Choose how a person's distance is measured with `POSE_DEPTH_SOURCE`:
  `"keypoints"` (default) samples the depth map at the shoulders and hips;
  `"segmentation"` uses a person mask from the segmentation model, which costs
  an extra model run per frame.
- Adjust `HOST`, `PORT`, `CAMERA_INDEX`, image sizes, the depth rate
  (`DEPTH_MAX_FPS`), smoothing, tracking, and movement thresholds.

For example, to try another Ultralytics object-detection checkpoint, put its
`.pt` file in the `Python Application/weights` folder and add an entry to
`MODELS` in `config.py`, using just the file name as `path`:

```python
ModelConfig(
    path="my_detector.pt",
    conf=0.25,
    show_depth=True,
)
```

Keep the existing list brackets and commas when adding entries. The overlay
labels each box with the class names that Ultralytics reads from the model.
The included `face_model.pt` and `fire_model.pt` can be enabled the same way.
Available standard Ultralytics checkpoints (such as `yolo26n.pt`) can be
downloaded automatically on first use; Ultralytics saves them in the folder
you start the application from, so move the file into `weights/` to keep all
models together. Custom weights must be trained or downloaded separately and
placed in `weights/`.

Other useful places to explore:

- [`depth.py`](<Python Application/depth.py>) selects webcam or ESP32 input and
  assembles the application.
- [`models.py`](<Python Application/models.py>) adapts object-detection and
  depth model results.
- [`movement.py`](<Python Application/movement.py>) contains pose tracking,
  person depth (from keypoints or segmentation), camera-motion compensation,
  and movement classification.
- [`stream.py`](<Python Application/stream.py>) runs inference and draws the
  on-screen overlay.
- [`receiver.py`](<Python Application/receiver.py>) receives ESP32 frames or
  reads webcam frames.
- [`telemetry.py`](<Python Application/telemetry.py>) writes the timing log
  (`timelog`) and the video recording (`record`).

The included detection, pose, segmentation, and depth weights have different
tasks. A standard detection checkpoint can be added to `MODELS`, but replacing
the pose/segmentation/depth weights requires a model that produces the output
that part of the code expects; a detection-only model is not a drop-in
replacement for those tasks. Change the corresponding processing code as
needed, and run the unit tests after modifying behavior.

For model selection and training, see the official Ultralytics
[object-detection guide](https://docs.ultralytics.com/tasks/detect/),
[model training guide](https://docs.ultralytics.com/modes/train/), and
[Ultralytics Platform](https://platform.ultralytics.com/) for finding,
annotating data, and training/exporting models. Check model and dataset
licenses and confirm compatibility with this application's expected task and
Ultralytics version before using a checkpoint.

### Run tests

With the virtual environment active and dependencies installed, run test
discovery from the repository root. If your terminal is in the `Python
Application` folder, return to the repository root with `cd ..` first:

```sh
python -m unittest discover -s "Python Application/Testing" -p "test_*.py"
```

The test files locate the application modules relative to their own location,
so discovery can also be run from another working directory by passing the
absolute path to `Testing`, for example:

```powershell
python -m unittest discover -s "C:\path\to\depth\Python Application\Testing" -p "test_*.py"
```

The tests replace the models, network connections, and window mostly with
stand-ins, so they check the application's logic without a camera or an
ESP32.

To measure statement coverage, install Coverage.py in the active environment
and run these commands from the `Python Application` folder:

```sh
python -m pip install coverage
python -m coverage run -m unittest discover -s Testing -p "test_*.py"
python -m coverage report --include="config.py,depth.py,models.py,movement.py,receiver.py,stream.py,telemetry.py"
```

`--include` limits the report to the seven application modules. The 202 tests
cover about 99 % of their statements.

### Latency benchmark

[`Testing/latency_benchmark.py`](<Python Application/Testing/latency_benchmark.py>)
runs the real receiver, inference, depth, and display code against a simulated
camera that moves people across the image at a known speed. It reports how far
the overlay trails the video, how old a frame is when it is shown, and how far
the drawn person boxes are from where the pose model finds the person on that
frame. Run it from the `Python Application` folder:

```sh
python Testing/latency_benchmark.py . run1 [seconds] [camera_fps] [speed_px_s]
```

The defaults are 20 seconds, 15 frames per second, and 120 pixels per second.
Set the environment variable `BENCH_SYNC=0` to measure the older display mode,
in which the newest frame is shown with the latest available results.
