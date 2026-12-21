# Smart Turf Umpire - camera and installation brief

**Purpose:** Request a quote and on-site demonstration for cameras that can capture cricket and tennis-ball deliveries on a small turf pitch, in daylight and under floodlights. We need usable source footage for live ball tracking, bounce review, and later wide, no-ball, and run-out decisions. Please propose equipment for the actual venue dimensions and lighting, not only a catalog model.

**Status:** Our current software analyzes recorded clips and has a single-camera preview/buffer. Multi-camera synchronization and live low-latency decisions are development work. Buying cameras alone will not make the existing system production ready.

## 1. Camera positions to quote

| View | Purpose | Pilot | Full installation |
| --- | --- | --- | --- |
| End-on delivery camera, elevated behind one wicket | See release, full flight, bounce, striker, and pitch markings | Required | Required |
| Elevated side/oblique pitch camera | Resolve bounce location and reject glare or objects that resemble the ball | Required | Required |
| Side-on crease camera at striker end | See popping crease, grounded bat/foot, wicket and bails in one frame | Optional | Required for run-out review |
| Side-on crease camera at non-striker end | Same evidence at the other wicket | Optional | Required for run-out review |
| Wide overview camera | Identify bowler delivery versus fielder throw, player positions, and play context | Optional | Recommended |

Mount cameras rigidly and safely, protect them from balls and weather, and keep floodlights out of the direct optical path where possible. The end-on and side cameras must show the calibrated middle line and pitch edges. The dealer should provide a field-of-view drawing using site measurements and proposed lens focal lengths. Avoid a single very wide view that reduces the far-away ball to only a few pixels.

## 2. Minimum proposal for ball cameras

| Item | Request to dealer |
| --- | --- |
| Sensor and image | Color, at least 1920 x 1080 native pixels; global shutter strongly preferred. Quote sensor size and lens model. |
| Frame rate | At least **120 real source frames/second at the quoted resolution and stream format**, with 160-240 fps preferred if the night-lighting test supports it. Quote effective delivered fps, not an interpolated playback rate. |
| Exposure | Manual, locked shutter of about 1/2000 s in daylight and 1/1000-1/2000 s under floodlights if exposure remains usable. Lock gain, focus, white balance, sharpening and noise reduction for repeatability. |
| Ball detail | At the farthest point that matters, the smallest ball used at the venue should be at least 8-12 pixels across in the original recording; 12-20 is preferred. Demonstrate this with actual yellow/green, red and white balls. |
| Optics | Fixed or lockable varifocal lens with focus held throughout the pitch. Show near/far ball size, focus and distortion. Do not use digital zoom as a substitute for optical resolution. |
| Night image | Supply unedited source footage during an actual night game. Ball edges and pitch lines must remain visible without severe motion blur, LED banding, clipped floodlights or excessive gain noise. |
| Interface | Documented local stream or camera SDK (RTSP/ONVIF for IP cameras, or GigE Vision/USB3 Vision with SDK for industrial cameras). No cloud-only or phone-app-only access. Provide source timestamps and frame-drop diagnostics. |
| Outdoor installation | Suitable enclosure/IP rating, protected connectors, heat management, stable mount, surge protection, UPS and safe cable routing. |

The 120 fps and shutter targets are **procurement targets**, subject to testing at the venue. At 30 m/s, the ball moves about 25 cm between 120 fps frames and 12.5 cm between 240 fps frames. A 1/1000 s exposure spans about 3 cm of travel; 1/2000 s spans about 1.5 cm. Extra pixels cannot recover a blurred or missed instant of ground contact. A 30 fps CCTV feed should be used only for overview, not as the sole bounce camera.

## 3. Timing, network and recording

- Provide a way to synchronize the high-speed cameras: hardware trigger preferred, or PTP on compatible cameras and network equipment. State measured clock offset and drift. For close run-out reviews, target less than one 120 fps frame of inter-camera timing error and document the actual result.
- Use wired connections. Show the bandwidth calculation for every selected pixel format, fps, camera count and compression setting. Raw 1920 x 1080 x 120 fps x 8 bits is roughly 2.0 Gb/s **per camera** before overhead, so a 1 Gb/s link is not enough for that raw mode.
- Record the original camera stream locally with timestamps, frame numbers and a short rolling buffer. Include storage estimate, retention settings, secure access, UPS runtime and recovery after power loss.
- If using compressed IP video, demonstrate that 120 fps actually arrives at the recorder and inference computer without dropped frames or strong compression artifacts. Quote stream latency. Never rely only on the low-fps browser preview.
- Quote a separate on-site GPU computer sized by a measured multi-stream benchmark. Include camera capture, decoding, detection, tracking, rendering and recording in the benchmark. A camera quote alone does not establish real-time performance.

## 4. Future umpiring functions to support

- **Bounce and venue-specific no-ball rule:** both views must make the first genuine bounce and the venue's marked middle line visible. Software must distinguish a bowler's delivery from a later fielder throw. Calls close to a line need an uncertainty band and human review; exact single-pixel bounce certainty cannot be guaranteed from ordinary video.
- **Wide:** retain a clear view of the ball path past the striker, wicket, marked lines and the striker's position. A wide is not determined from bounce position alone. Configure the venue's playing conditions before implementation.
- **Run-out:** dedicated side-on views need to show the crease, grounded bat/body and the moment the wicket is fairly put down. These views require accurate timing and may need 120-240 fps, good lighting and manual review of close events.
- **Other decisions:** save synchronized evidence clips and a decision audit trail. Do not promise automated official calls before testing against manually reviewed matches and the venue's written rules.

## 5. Required quote and acceptance demonstration

Please provide **two or three equipment options** (minimum workable and recommended), with exact camera and lens model numbers, sensor/shutter type, native resolution, delivered fps at the proposed settings, tested exposure at night, field-of-view diagram, synchronization method, output protocol/SDK, enclosure and mount, cable/switch/PoE or power, recorder/GPU computer, storage, UPS, installation, warranty, support and itemized total cost.

Before purchase, perform an on-site pilot and deliver untouched 10-20 second source clips from all cameras at once, in both daylight and floodlight conditions. Include overarm and underarm bowling, fast and slow balls, multiple ball colors, a bounce near the middle line, a fielder return throw, a bat/ball overlap, and a run-out rehearsal. We will check true fps, dropped frames, near/far ball pixel diameter, blur, glare, line visibility, cross-camera timing and whether the footage improves tracking over our present clips. Agree measurable acceptance thresholds after this pilot; do not infer them from a product sheet.

## Reference links for the dealer

- Basler ace 2 a2A1920-160umBAS example: 1920 x 1200, global shutter, 160 fps, USB 3.0. This is an example sensor class, not a preselected purchase: https://www.baslerweb.com/en-us/shop/a2a1920-160umbas/
- Basler on exposure and motion blur: https://docs.baslerweb.com/optimizing-image-quality
- Basler on PTP synchronization and network dependence: https://docs.baslerweb.com/precision-time-protocol
- Basler lighting note on short exposures and PWM artifacts: https://docs.baslerweb.com/operating-information-%28basler-camera-lights%29
- ONVIF Profile T capabilities for IP video: https://www.onvif.org/profiles/profile-t/
- MCC 2026 Laws for standard cricket; venue rules may differ: https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf

Prepared 12 December 2026 for Smart Turf Umpire.
