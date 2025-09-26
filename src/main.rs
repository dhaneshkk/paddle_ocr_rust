use paddleocr_rs::{Det, Rec};
use image::{DynamicImage, GenericImageView, imageops::{resize, FilterType}};
use anyhow::Result;

fn main() -> Result<()> {
    // --- Load OCR models ---
    let mut det = Det::from_file("models/PP-OCRv5_server_det_infer.onnx")?;
    let mut rec = Rec::from_file(
        "models/PP-OCRv5_server_rec_infer.onnx",
        "ppocr_keys_v1.txt",
    )?;

    // --- Load input image ---
    let img_path = "./test/test.png";
    let img = image::open(img_path)?.to_rgb8();
    let (orig_w, orig_h) = img.dimensions();
    let mut img = DynamicImage::ImageRgb8(img);

    // --- Get model expected input size ---
    let input_shape = det.model.inputs[0].dimensions(); // [batch, channel, height, width]
    let target_h: u32 = input_shape[2].unwrap().try_into()?;
    let target_w: u32 = input_shape[3].unwrap().try_into()?;

    // --- Resize while preserving aspect ratio ---
    let scale_w = target_w as f32 / orig_w as f32;
    let scale_h = target_h as f32 / orig_h as f32;
    let scale = scale_w.min(scale_h); // fit within target

    let new_w = (orig_w as f32 * scale).round() as u32;
    let new_h = (orig_h as f32 * scale).round() as u32;

    img = resize(&img, new_w, new_h, FilterType::Triangle);

    // --- Optional padding to exact target size ---
    let mut padded_img = DynamicImage::new_rgb8(target_w, target_h);
    let x_offset = (target_w - new_w) / 2;
    let y_offset = (target_h - new_h) / 2;
    image::imageops::replace(&mut padded_img, &img, x_offset.into(), y_offset.into());

    // --- Run detection ---
    let boxes = det.find_text_img(&padded_img)?;
    if boxes.is_empty() {
        println!("No text detected.");
        return Ok(());
    }

    // --- Run recognition ---
    for sub_img in boxes {
        let text = rec.predict_str(&sub_img)?;
        println!("Detected text: {}", text);
    }

    Ok(())
}
