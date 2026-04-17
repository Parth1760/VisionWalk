
# @app.post("/detect")
# async def detect_object(file: UploadFile = File(...)):
#     image_path = f"{UPLOAD_DIR}/{datetime.now().timestamp()}_{file.filename}"

#     try:
#         # ✅ unique filename (important for realtime)
#         with open(image_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)

#         img = load_image(image_path)
#         # 🔥 FASTER inference
#         results = yolo_model(img, imgsz=640, conf=0.35)

#         boxes = results[0].boxes

#         if boxes is None or len(boxes) == 0:
#             return {
#                 "objects": [],
#                 "message": "No object detected"
#             }

#         detected_objects = []

#         width = img.shape[1]

#         for box in boxes:
#             cls_id = int(box.cls[0])
#             conf = float(box.conf[0])

#             name = yolo_model.names[cls_id]             # ✅ Get position
#             x_center = float(box.xywh[0][0])

#             if x_center < width * 0.33:
#                 position = "left"
#             elif x_center < width * 0.66:
#                 position = "center"
#             else:
#                 position = "right"

#             detected_objects.append({
#                 "name": name,
#                 "confidence": round(conf, 2),
#                 "position": position
#             })

#         # ✅ Sort by confidence
#         detected_objects = sorted(
#             detected_objects,
#             key=lambda x: x["confidence"],
#             reverse=True
#         )

#         # Save only top 3 (log light rahe)
#         save_log({
#             "type": "detect",
#             "objects": detected_objects[:3],
#             "time": datetime.now().isoformat()
#         })
#         return {
#             "objects": detected_objects[:5],  # send top 5 only
#             "top_object": detected_objects[0]["name"]
#         }

#     except Exception as e:
#         print("YOLO ERROR:", e)

#         return {
#             "objects": [],
#             "message": "Detection failed"
#         }

#     finally:
#         if os.path.exists(image_path):
#             os.remove(image_path)
