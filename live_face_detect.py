import cv2

# 1. 加载人脸分类器
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. 打开摄像头 (0 代表默认摄像头，如果是外接摄像头可能是 1 或 2)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ 无法打开摄像头，请检查连接或权限设置。")
    exit()

print("🎥 摄像头已启动！按 'q' 键退出程序...")

while True:
    # 3. 读取一帧画面
    # ret: 是否成功读取 (True/False)
    # frame: 具体的图像数据
    ret, frame = cap.read()

    if not ret:
        print("❌ 读取画面失败")
        break

    # 4. 预处理 (和之前一样，转灰度以提高速度)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. 检测人脸
    # 注意：实时检测通常参数可以稍微宽松一点，保证速度
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # 6. 在画面上画框
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0,255, 2),2)
        # 可选：在框上写个字
        cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0 ,255),1)

    # 7. 显示结果窗口
    cv2.imshow('Real-time Face Detection', frame)

    # 8. 监听键盘按键
    # waitKey(1) 表示等待 1 毫秒，如果期间按了键，就返回键的 ASCII 码
    key = cv2.waitKey(1) & 0xFF

    # 如果按下了 'q' 键，跳出循环
    if key == ord('q'):
        break

# 9. 清理资源
cap.release()  # 释放摄像头
cv2.destroyAllWindows()  # 关闭所有窗口
print("👋 程序已退出。")
