from PIL import Image
import google.generativeai as genai
import json

genai.configure(api_key="GEMINI API KEY")

model = genai.GenerativeModel("gemini-2.5-flash")

img = Image.open("dataset/images/test/case_001/img_1.jpg")

prompt = """
Look at this image.

Return ONLY valid JSON:

{
  "object_type":"",
  "object_part":"",
  "issue_type":"",
  "severity":"",
  "damage_visible":true
}
"""

response = model.generate_content([prompt, img])

print(response.text)