
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Ferning Pattern Detection",
        page_icon="🔬"
        )

        st.title("Ferning Pattern Detection")

        st.write(
            "Upload an image of a dried fluid sample "
                "to analyse its ferning pattern."
                )

                @st.cache_resource
                def load_model():
                    return tf.keras.models.load_model("ferning_model.keras")

                    model = load_model()

                    uploaded_file = st.file_uploader(
                        "Upload your sample image",
                            type=["jpg", "jpeg", "png"]
                            )

                            if uploaded_file is not None:

                                image = Image.open(uploaded_file).convert("RGB")

                                    st.image(image, use_container_width=True)

                                        if st.button("Analyse Sample"):

                                                img = image.resize((224, 224))

                                                        img_array = np.array(img) / 255.0

                                                                img_array = np.expand_dims(img_array, axis=0)

                                                                        prediction = model.predict(img_array)

                                                                                score = float(prediction[0][0])

                                                                                        st.write("Prediction score:", score)

                                                                                                if score >= 0.5:
                                                                                                            st.success("Predicted: Positive")
                                                                                                                    else:
                                                                                                                                st.info("Predicted: Negative")

                                                                                                                                        st.caption(
                                                                                                                                                    "Experimental demonstration only. "
                                                                                                                                                                "Not intended for clinical diagnosis."
                                                                                                                                                                        )
                                                                                                                                        
