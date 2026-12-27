    
import fitz
import os


def pdf_to_pages(pdf_path):
    name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_folder = f"output/{name}"

    os.makedirs(output_folder, exist_ok=True)

    doc = fitz.open(pdf_path)

    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=200)
        pix.save(f"{output_folder}/{name}_page-{i+1:02d}.png")

    print("Saved", len(doc), "pages in", output_folder)

    return output_folder


if __name__ == "__main__":
    pdf_to_pages(input("Enter PDF path: ").strip().strip('"'))