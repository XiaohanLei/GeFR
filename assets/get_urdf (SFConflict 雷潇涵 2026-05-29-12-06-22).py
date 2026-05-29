#!/usr/bin/env python3
import rospy
import sys

def main():
    rospy.init_node('export_urdf')
    if len(sys.argv) != 2:
        print("Usage: rosrun your_package export_urdf.py output.urdf")
        return
    output_file = sys.argv[1]
    
    try:
        robot_description = rospy.get_param('/robot_description')
        with open(output_file, 'w') as f:
            f.write(robot_description)
        print(f"success export urdf to {output_file}")
    except rospy.ROSException as e:
        print(f"fail to get params: {e}")
    except Exception as e:
        print(f"fail to write: {e}")

if __name__ == '__main__':
    main()