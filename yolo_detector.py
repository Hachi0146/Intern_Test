import os
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import cv2 

# แก้ปัญหา Library บางตัวชนกันจนทำให้โปรแกรมเด้ง
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

model = YOLO("yolov8n.pt")

def draw_boxes(frame, boxes):
    """Draw detected bounding boxes on image frame"""
    
   
    annotator = Annotator(frame)
    
       
    for box in boxes:
         class_id = box.cls  
         class_name = model.names[int(class_id)]  
         coordinator = box.xyxy[0]  

        # กำหนดสี Bounding Box เป็นสีน้ำเงิน
         blue_color = (255, 0, 0)

         annotator.box_label(
            box=coordinator, label=class_name, color=blue_color
        )

    return annotator.result()

def detect_object(frame):
    """Detect object from image frame"""
    
    
    results = model.track(frame, persist=True, classes=[15], verbose=False)

    for result in results:
        frame = draw_boxes(frame, result.boxes)
     
    return frame


if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv2.VideoCapture(video_path, cv2.CAP_ANY)

    while cap.isOpened():
        ret, frame = cap.read()

        if ret:
           
            frame_result = detect_object(frame)

            
            text = "Pornvilun + Clicknext-Internship-2024"
            
            # คำนวณความกว้างของข้อความ เพื่อนำไปจัดให้อยู่ชิดขวา
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = frame_result.shape[1] - text_size[0] - 10
            
            # วาดตัวหนังสือสีขาว (255, 255, 255)
            cv2.putText(frame_result, text, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
            cv2.imshow("Video", frame_result)
            
            # รอรับคำสั่งคีย์บอร์ด และถ้ากดปุ่ม 'q' ให้หยุดทำงาน
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        else:
            break

   
    cap.release()
    cv2.destroyAllWindows()