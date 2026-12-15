# Stick It! 🤸

Upload a short video of a gymnastics skill and Stick It! points out mistakes, gives a score, and shows the moment it measured.

It is a project for the 2027 Presidential SI Challenge. The name comes from "sticking" a skill, and its initials are S.I., just like the challenge.

## How it works

1. **Pose model.** Google's MediaPipe Pose Landmarker finds 33 body points in each video frame (10 frames per second).
2. **Rules.** For each skill, the app measures joint angles and positions while the gymnast holds the shape. Then it checks them against coaching rules such as "front knee straight", "hips all the way down" or "toes pointed".
3. **Feedback.** Each mistake takes points off a score out of 100: 5 for a minor mistake, 12 for a medium one and 20 for a major one.

Skills it checks: front split, straddle, pike sit, V-sit, L-sit, handstand, candlestick, bridge, hollow hold, arch hold, plank and arabesque. The front split rules were tested against a coach's comments on 30 real clips. The other skills were tested only with stick-figure test cases so far.

![How the app works](docs/fig_architecture.png)

## Privacy

Everything runs in your browser. Your video is never uploaded anywhere: the page only downloads the pose model from Google and jsDelivr.

## Run it on your computer

You need Python 3.

- Windows: double-click `start.bat`
- Or run `python serve.py` and open http://localhost:8000/

## Limits

- It is not a coach and can be wrong, so always train with a qualified coach.
- It works best with a side-on camera, the whole body in view and good light.
- The front split rules were tuned on the same 30 clips they were tested on, so new videos may score differently.

## Credits

The code was written with help from Claude (an AI by Anthropic) through Claude Code. The pose model is Google MediaPipe.
