# shell.nix

{
  pkgs ? import <nixpkgs> { },
}:

pkgs.mkShell {
  name = "rag-finetune-env";
  packages = with pkgs; [
    ollama
    gcc # Provides libstdc++.so.6 for PyMuPDF and other C++ dependencies
    (python3.withPackages (
      ps: with ps; [
        pymupdf # For CBZ handling and OCR integration
        pillow # For image resizing in pre-processing
        pytesseract # Python wrapper for Tesseract (if not using PyMuPDF's built-in)
        langchain
        langchain-community
        langchain-ollama
        uv
        langchain-chroma
        pypdf
        vllm
        unsloth # May require additional configuration if not fully packaged
        datasets # For fine-tuning datasets
        trl # For SFTTrainer
        # This is for training on CBZ images
        tesseract # For OCR engine
      ]
    ))
  ];
  shellHook = ''
    echo "Welcome to your RAG and fine-tuning environment!"
    echo "Setting Python env with uv..."
    export LD_LIBRARY_PATH=${pkgs.gcc.cc.lib}/lib:$LD_LIBRARY_PATH
    export TESSDATA_PREFIX=${pkgs.tesseract}/share/tessdata
    UV_VENV_CLEAR=1 uv venv .venv
    uv pip install langchain langchain-community langchain-ollama langchain-chroma pypdf pymupdf pytesseract pillow jq
    source .venv/bin/activate
  '';
}
