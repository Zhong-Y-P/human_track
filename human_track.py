import cv2
import mediapipe as mp
import time
import math
import numpy as np
import os
import ffmpeg



## Pose Module
detection_confidence = 0.5
tracking_confidence = 0.5
alpha = 1.0
beta = 1.0

#封装MediaPipe Pose模块,功能为姿态估计
class poseDetector():

    def __init__(self, mode=False, upBody=False, smooth=True,
                 detectionCon=detection_confidence, trackCon=tracking_confidence):

        self.mode = mode
        self.upBody = upBody
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose()
       #self.pose = self.mpPose.Pose(self.mode, self.upBody, self.smooth,
       #                               self.detectionCon, self.trackCon)

    def findPose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)
        if self.results.pose_landmarks:
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks,
                                           self.mpPose.POSE_CONNECTIONS,
                                           self.mpDraw.DrawingSpec(color=(255,255,10), thickness=3, circle_radius=3),
                                           self.mpDraw.DrawingSpec(color=(0,0,255), thickness=3, circle_radius=1))
        return img

    def findPosition(self, img, draw=True):
        self.lmList = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                # print(id, lm)
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return self.lmList

    def findAngle(self, img, p1, p2, p3, draw=True):

        # Get the landmarks
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        x3, y3 = self.lmList[p3][1:]

        # Calculate the Angle
        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360

        # print(angle)

        # Draw
        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)
            cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 3)
            cv2.circle(img, (x1, y1), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), 15, (0, 0, 255), 2)
            cv2.circle(img, (x2, y2), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 15, (0, 0, 255), 2)
            cv2.circle(img, (x3, y3), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x3, y3), 15, (0, 0, 255), 2)
            cv2.putText(img, str(int(angle)), (x2 - 50, y2 + 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
        return angle


##################################
##################################
def calculate_angle(a,b,c):
    a = np.array(a) # First
    b = np.array(b) # Mid
    c = np.array(c) # End
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle >180.0:
        angle = 360-angle
        
    return angle 

###############################
###############################
def image_resize(image, width=None, height=None, inter=cv2.INTER_AREA):
    # initialize the dimensions of the image to be resized and
    # grab the image size
    dim = None
    (h, w) = image.shape[:2]

    # if both the width and height are None, then return the
    # original image
    if width is None and height is None:
        return image

    # check to see if the width is None
    if width is None:
        # calculate the ratio of the height and construct the
        # dimensions
        r = height / float(h)
        dim = (int(w * r), height)

    # otherwise, the height is None
    else:
        # calculate the ratio of the width and construct the
        # dimensions
        r = width / float(w)
        dim = (width, int(h * r))

    # resize the image
    resized = cv2.resize(image, dim, interpolation=inter)

    # return the resized image
    return resized

###############################
###############################

#parameters
mpDraw = mp.solutions.drawing_utils
mpPose = mp.solutions.pose
pose = mpPose.Pose()
detector = poseDetector()

drawColor = (0, 255, 0) #
drawColorInput = (0, 255, 255)
brushThickness= 10
xp, yp = 0, 0 #coordinate

#修改2：为了动态匹配画布尺寸
#imgCanvas = np.zeros((1080, 1920, 3), np.uint8) #Create canvas for drawing

drawing_spec = mpDraw.DrawingSpec(thickness=2, circle_radius=2)

#video path 
video_demo = r"examples/pro_ex.mp4"

#修改1：
path=r"Input\Amateur_slowed.mp4"

cap = cv2.VideoCapture(path)

#get width, height, fps from capture
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_input = int(cap.get(cv2.CAP_PROP_FPS))

fps = 0
i = 0

# Download the frame
fourcc = cv2.VideoWriter_fourcc(*'avc1')
w = int(cap.get(3))
h = int(cap.get(4))
output_img = 'output/output.mp4'
output_img = cv2.VideoWriter(output_img, fourcc, 20.0, (w,h))

# Download the canvas
output_canv = 'output_paths/output_path.mp4'
output_canv = cv2.VideoWriter(output_canv, fourcc, 20.0, (w,h))

with mpPose.Pose() as pose:
    prevTime = 0

    while cap.isOpened():
        i +=1
        ret, img = cap.read()
        if ret == True:
            
            #修改3：增加动态匹配
            if 'imgCanvas' not in locals(): # 或者用 globals()，取决于作用域
                h, w, c = img.shape
                imgCanvas = np.zeros((h, w, 3), dtype=np.uint8)
                xp, yp = 0, 0 # 重置轨迹起点坐标

            img = detector.findPose(img)
            imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = pose.process(imgRGB)
            img.flags.writeable = True
            lmList = detector.findPosition(img, draw=False)


            # Extract landmarks
            try:
                landmarks = results.pose_landmarks.landmark
                # Get coordinates
                shoulder = [landmarks[mpPose.PoseLandmark.RIGHT_SHOULDER.value].x,landmarks[mpPose.PoseLandmark.RIGHT_SHOULDER.value].y]
                elbow = [landmarks[mpPose.PoseLandmark.RIGHT_ELBOW.value].x,landmarks[mpPose.PoseLandmark.RIGHT_ELBOW.value].y]
                wrist = [landmarks[mpPose.PoseLandmark.RIGHT_WRIST.value].x,landmarks[mpPose.PoseLandmark.RIGHT_WRIST.value].y]

                # Calculate angle
                angle = round(calculate_angle(shoulder, elbow, wrist),1)

            except:
                pass   

            if len(lmList) !=0:
                #wrist position
                x1, y1 = lmList[16][1:]
                # Add a circle in the wrist position
                cv2.circle(img, (x1, y1), 5, drawColorInput, cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                
                #Draw a line that tracks the location of the wrist
                cv2.line(img, (xp, yp), (x1, y1), drawColorInput, 10)
                if drawColor == (0, 0, 0) :
                    cv2.line(img, (xp, yp), (x1, y1), drawColorInput, brushThickness)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColorInput, brushThickness)
                else:
                    cv2.line(img, (xp, yp), (x1, y1), drawColorInput, 10)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColorInput, 10)

                xp, yp = x1, y1

            #Blend canvas with the frame
                img = cv2.addWeighted(img,alpha,imgCanvas,beta,0) 

            # Save the video
                output_img.write(np.uint8(img))
                output_canv.write(np.uint8(imgCanvas))
        else:
            cap.release()
            output_img.release()
            output_canv.release()
            cv2.destroyAllWindows()
            break   
        
        currTime = time.time()
        fps = 1 / (currTime - prevTime)
        prevTime = currTime 


        img = cv2.resize(img,(0,0),fx = 0.8 , fy = 0.8)
        img = image_resize(img, width = 640)


print('Video processing finished. Output saved to output/output.mp4 and output_paths/output_path.mp4')

#pro example motion
path2 = r"output_paths/output_path.mp4"
video2 = cv2.VideoCapture(path2)

#User input motion
path3 = r'output_paths/example_karlovic_path.mp4'
video3 = cv2.VideoCapture(path3)

new_width = int(video2.get(3))
new_height = int(video2.get(4))

vid3_width = int(video3.get(3))
vid3_height =int(video3.get(4))

#Comparison video
output2 = r'output_paths/result_combined_path.mp4'
output2 = cv2.VideoWriter(output2, fourcc, 20.0, (new_width,new_height))

black = np.zeros((new_height,new_width), dtype = "uint8")

#修改7：增加时间对齐，先定义存储变量
last_frame1 = None
last_frame2 = None

while True:
    ret1, frame1 = video2.read()
    ret2, frame2 = video3.read()

    #修改8：把or条件改为and，确保两段视频都结束才退出循环

    if ret1 == False and ret2 == False:
        video2.release()
        video3.release()
        output2.release()
        break
    
    #修改9：增加时间对齐，确保两帧的时间戳一致
    if ret1:
        last_frame1 = frame1
    else:
        frame1 = last_frame1
    if ret2:
        last_frame2 = frame2
    else:
        frame2 = last_frame2
    

    #修改5
    # --- 新增代码：确保两帧尺寸一致 ---
    if frame1 is not None and frame2 is not None:
    # 1. 确保两帧的通道数一致（通常应为3通道BGR）
        if len(frame1.shape) != len(frame2.shape):
        # 如果一个是灰度图，转为彩色
            if len(frame1.shape) == 2:
                frame1 = cv2.cvtColor(frame1, cv2.COLOR_GRAY2BGR)
            if len(frame2.shape) == 2:
                frame2 = cv2.cvtColor(frame2, cv2.COLOR_GRAY2BGR)
    
    # 2. 确保两帧的高度和宽度一致
    if frame1.shape[:2] != frame2.shape[:2]:
        # 将 frame2 缩放到与 frame1 相同的尺寸
        frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

    
    resultFrame = cv2.addWeighted(frame1,1,frame2,1,0)
    output2.write(np.uint8(resultFrame))

print('Comparison video saved to output_paths/result_combined_path.mp4')
cv2.destroyAllWindows()