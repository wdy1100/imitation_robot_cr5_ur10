urx is a python library to control the robots from [Universal Robots](https://www.universal-robots.com/). It is published under the LGPL license and comes with absolutely no guarantee.

It is meant as an easy to use module for pick and place operations, although it has been used for welding and other sensor based applications that do not require high control frequency.

Both the 'secondary port' interface and the real-time/matlab interface of the UR controller are used. urx can optionally use the [python-math3d](https://github.com/mortlind/pymath3d)(GPL) library to receive and send transformation matrices to the robot urx is known to work with all release robots from Universal Robot.

urx was primarily developed by [Olivier Roulet-Dubonnet](https://github.com/oroulet) for [Sintef Raufoss Manufacturing](http://www.sintef.no/manufacturing/).

# Install

enter python-urx directory and run:

```
python setup.py install
or  pip install -e .

```

If you have an **ATI force sensor**, enter the NetFT-master directory and run:

```
python setup.py install
or  pip install -e .
```

If you have a **Mesh-Mind Industrial 3D Camera**, enter your python env and run:

```python
pip install MechEyeAPI 
```

Our camera can use the MechEyeAPI of 2.5.0 and below. Besides, you should also install the MeshMind SDK for your system. You can find information in https://downloads.mech-mind.com.cn/?tab=tab-sdk.

# Robot Example use:

**See the docs in docs/如何与上位机数据交互.pdf**

For UR robot simply use:  You can see the files under examples

Before run python file, remember to change the robot IP address to your robot, and change your laptop IP address.

**Simply move the robot to a desired position:**
simple.py
test_all.py
test_movep.py

**Test the state of the robot:**
get_realtime_data.py

# Robotiq Gripper

urx can also control a Robotiq gripper attached to the UR robot.  The robotiq class was primarily developed by [Mark Silliman](https://github.com/markwsilliman).

# ATI Force Sensor

urx can also control an ATI force sensor attached to the UR robot.
Examples of how to use the ATI force sensor with urx can be found in the examples/examples_ATI directory.

There is also a already program to connect ATI force sensor, see **examples/ATINetFT.jar(tested on windows 10)**, see the docs **docs/9620-05-NET FT.pdf**

# MeshMind Camera

If you have install the MechEyeAPI and MeshMind SDK, you can use the MeshMind Industrial 3D Camera with python.
Examples of how to use the MeshMind Camera with urx can be found in the mesh-mind directory.
