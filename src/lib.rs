// src/lib.rs

mod det;
mod error;
mod rec;

pub use det::Det;
pub use error::PaddleOcrError;
pub use rec::Rec;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() -> Result<(), Box<dyn std::error::Error>> {
        // FIX: Make det instance mutable.
        let mut det = Det::from_file("/home/ubuntu/paddleocr_rs/models/PP-OCRv5_server_det_infer.onnx")?;

        // FIX: Make rec instance mutable.
        let mut rec = Rec::from_file(
            "/home/ubuntu/paddleocr_rs/models/PP-OCRv5_server_rec_infer.onnx",
            "/home/ubuntu/paddleocr_rs/ppocr_keys_v1.txt",
        )?;
        let img = image::open("/home/ubuntu/paddleocr_rs/images/ppocr_img/imgs_en/254.jpg")?;

        // This call is now valid because det is mutable.
        for sub in det.find_text_img(&img)? {
            // This call is now valid because rec is mutable.
            let text = rec.predict_str(&sub)?;
            println!("{}", text);
        }
        Ok(())
    }
}