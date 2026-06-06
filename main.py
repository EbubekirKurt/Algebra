import os
import numpy as np
from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models, callbacks
from tqdm import tqdm
import tempfile
import uuid

app = Flask(__name__)

MODEL_DIR = './saved_model'
MODEL_PATH = os.path.join(MODEL_DIR, 'model.keras')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.npy')

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
THRESHOLD = 70.0

model = None
class_names = None

CLASS_TRANSLATIONS = {
    "acura_cl_1997": "Acura CL 1997",
    "acura_ilx_2014": "Acura ILX 2014",
    "acura_integra_2001": "Acura Integra 2001",
    "audi_a6_2015": "Audi A6 2015",
    "audi_a8_2013": "Audi A8 2013",
    "audi_r8_2010": "Audi R8 2010",
    "audi_tt_2016": "Audi TT 2016",
    "bmw_320i_2014": "BMW 320i 2014",
    "bmw_325i_2013": "BMW 325i 2013",
    "bmw_m6_2010": "BMW M6 2010",
    "buick_regal_2013": "Buick Regal 2013",
    "buick_skylark_1963": "Buick Skylark 1963",
    "cadillac_cts_2014": "Cadillac CTS 2014",
    "cadillac_deville_2009": "Cadillac DeVille 2009",
    "chevrolet_avalanche_2013": "Chevrolet Avalanche 2013",
    "chevrolet_camaro_2014": "Chevrolet Camaro 2014",
    "chevrolet_camaro_2015": "Chevrolet Camaro 2015",
    "chevrolet_silverado_2004": "Chevrolet Silverado 2004",
    "dodge_challenger_2016": "Dodge Challenger 2016",
    "dodge_grand caravan_2005": "Dodge Grand Caravan 2005",
    "ferrari_gtm_2008": "Ferrari GTM 2008",
    "fiat_five_hundred_2016": "Fiat 500 2016",
    "ford_expedition_2013": "Ford Expedition 2013",
    "ford_mustang_2016": "Ford Mustang 2016",
    "honda_accord_2016": "Honda Accord 2016",
    "honda_civic_2015": "Honda Civic 2015",
    "honda_civic_2016": "Honda Civic 2016",
    "hyundai_elantra_2015": "Hyundai Elantra 2015",
    "hyundai_elantra_2016": "Hyundai Elantra 2016",
    "jeep_cherokee_2015": "Jeep Cherokee 2015",
    "jeep_compass_2015": "Jeep Compass 2015",
    "landrover_lr4_2011": "Land Rover LR4 2011",
    "landrover_rangerover_2015": "Land Rover Range Rover 2015",
    "maserati_quattroporte_2008": "Maserati Quattroporte 2008",
    "mercedes_benz_cls550_2013": "Mercedes-Benz CLS 550 2013",
    "mercedes_benz_e320_2008": "Mercedes-Benz E320 2008",
    "mercedes_benz_e350_2016": "Mercedes-Benz E350 2016",
    "mercedes_benz_glk350_2014": "Mercedes-Benz GLK 350 2014",
    "mercedes_benz_sprinter_2016": "Mercedes-Benz Sprinter 2016",
    "mini_cooper_2014": "MINI Cooper 2014",
    "mini_cooper_2015": "MINI Cooper 2015",
    "mitsubishi_outlander_2015": "Mitsubishi Outlander 2015",
    "nissan_altima_2005": "Nissan Altima 2005",
    "nissan_sentra_2016": "Nissan Sentra 2016",
    "non-car": "Non-Car (Araç Değil)",
    "opel_astra_2007": "Opel Astra 2007",
    "porsche_911_1974": "Porsche 911 1974",
    "porsche_911_2013": "Porsche 911 2013",
    "ram_3500_2015": "RAM 3500 2015",
    "rambler_american_1959": "Rambler American 1959",
    "rollsroyce_silvershadow_1969": "Rolls-Royce Silver Shadow 1969",
    "rollsroyce_silverspur_1989": "Rolls-Royce Silver Spur 1989",
    "saturn_outlook_2010": "Saturn Outlook 2010",
    "subaru_forester_2016": "Subaru Forester 2016",
    "subaru_outback_2014": "Subaru Outback 2014",
    "subaru_outback_2015": "Subaru Outback 2015",
    "suzuki_samurai_1972": "Suzuki Samurai 1972",
    "suzuki_xl7_2009": "Suzuki XL7 2009",
    "tesla_s_2013": "Tesla Model S 2013",
    "toyota_4runner_2016": "Toyota 4Runner 2016",
    "toyota_camry_2015": "Toyota Camry 2015",
    "toyota_corolla_s_2015": "Toyota Corolla S 2015",
    "toyota_highlander_2016": "Toyota Highlander 2016",
    "toyota_landcruiser_1964": "Toyota Land Cruiser 1964",
    "toyota_landcruiser_2016": "Toyota Land Cruiser 2016",
    "toyota_matrix_2013": "Toyota Matrix 2013",
    "toyota_prius_2015": "Toyota Prius 2015",
    "toyota_prius_2016": "Toyota Prius 2016",
    "toyota_scion_2016": "Toyota Scion 2016",
    "toyota_tacoma_2015": "Toyota Tacoma 2015",
    "toyota_tacoma_2016": "Toyota Tacoma 2016",
    "toyota_tundra_2012": "Toyota Tundra 2012",
    "toyota_tundra_2016": "Toyota Tundra 2016",
    "toyota_venza_2013": "Toyota Venza 2013",
    "toyota_venza_2014": "Toyota Venza 2014",
    "toyota_yaris_2015": "Toyota Yaris 2015",
    "volkswagen_beetle_2015": "Volkswagen Beetle 2015",
    "volkswagen_golf_2014": "Volkswagen Golf 2014",
    "volkswagen_jetta_wagon_2006": "Volkswagen Jetta Wagon 2006",
    "volkswagen_passat_2015": "Volkswagen Passat 2015",
    "volkswagen_passat_2016": "Volkswagen Passat 2016",
    "volkswagen_routan_2012": "Volkswagen Routan 2012",
    "volkswagen_tiguan_2012": "Volkswagen Tiguan 2012",
    "volkswagen_tiguan_2013": "Volkswagen Tiguan 2013",
    "volkswagen_tiguan_2014": "Volkswagen Tiguan 2014",
    "volkswagen_touareg_2004": "Volkswagen Touareg 2004",
    "volkswagen_touareg_2012": "Volkswagen Touareg 2012",
    "volkswagen_vanagon_1987": "Volkswagen Vanagon 1987",
    "volvo_240_wagon_1992": "Volvo 240 Wagon 1992",
    "volvo_c70_convertible_2008": "Volvo C70 Convertible 2008",
    "volvo_v50_2007": "Volvo V50 2007",
    "volvo_v90_1998": "Volvo V90 1998",
    "volvo_xc60_2010": "Volvo XC60 2010",
    "volvo_xc90_2004": "Volvo XC90 2004",
}


class TqdmEpochCallback(callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epochs = self.params['epochs']
        print(f"\n{'='*60}")
        print(f"  Egitim basliyor  |  Toplam epoch: {self.epochs}")
        print(f"{'='*60}")

    def on_epoch_begin(self, epoch, logs=None):
        steps = self.params.get('steps', '?')
        self._pbar = tqdm(
            total=steps,
            desc=f"  Epoch {epoch+1:>2}/{self.epochs}",
            unit="batch",
            bar_format="  {l_bar}{bar:28}{r_bar}",
            dynamic_ncols=True,
        )

    def on_train_batch_end(self, batch, logs=None):
        self._pbar.update(1)
        self._pbar.set_postfix(
            loss=f"{logs.get('loss', 0):.4f}",
            acc=f"{logs.get('accuracy', 0):.4f}",
            refresh=False,
        )

    def on_epoch_end(self, epoch, logs=None):
        self._pbar.close()
        val_acc = logs.get('val_accuracy', 0)
        val_loss = logs.get('val_loss', 0)
        lr = logs.get('learning_rate', 0)
        print(f"  -> val_loss: {val_loss:.4f}  val_acc: {val_acc:.4f}  lr: {lr:.2e}")

    def on_train_end(self, logs=None):
        print(f"\n{'='*60}")
        print("  Egitim tamamlandi!")
        print(f"{'='*60}\n")


def create_model(num_classes):
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    base_model.trainable = True

    for layer in base_model.layers[:-10]:
        layer.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    return model


def train_and_save_model():
    dataset_path = './dataset'

    train_ds = image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    num_classes = len(class_names)
    model = create_model(num_classes)

    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    checkpoint_cb = callbacks.ModelCheckpoint(
        MODEL_PATH,
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )
    early_stopping_cb = callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    reduce_lr_cb = callbacks.ReduceLROnPlateau(patience=3, factor=0.2, verbose=1)

    class_weights = {
        i: 2.0 if class_name != "non-car" else 1.0 for i, class_name in enumerate(class_names)
    }

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        class_weight=class_weights,
        verbose=0,
        callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb, TqdmEpochCallback()]
    )

    np.save(CLASS_NAMES_PATH, class_names)


def load_model_and_classes():
    global model, class_names
    if os.path.exists(MODEL_PATH) and os.path.exists(CLASS_NAMES_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        class_names = np.load(CLASS_NAMES_PATH)
        print("Kayıtlı model ve sınıflar yüklendi.")
    else:
        print("Kayıtlı model bulunamadı, eğitim başlatılıyor...")
        train_and_save_model()
        model = tf.keras.models.load_model(MODEL_PATH)
        class_names = np.load(CLASS_NAMES_PATH)
        print("Model eğitildi ve yüklendi.")


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files:
            return "Lütfen bir resim yükleyin."

        file = request.files['image']
        if file.filename == '':
            return "Geçerli bir resim dosyası seçiniz."

        temp_path = os.path.join(tempfile.gettempdir(), str(uuid.uuid4()) + file.filename)
        file.save(temp_path)

        img = tf.keras.preprocessing.image.load_img(temp_path, target_size=IMG_SIZE)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        preds = model.predict(img_array)
        preds = preds[0]
        predicted_idx = np.argmax(preds)
        predicted_class = translate_class_name(class_names[predicted_idx])
        predicted_prob = preds[predicted_idx] * 100

        class_probabilities = sorted([
            {"name": translate_class_name(cn), "prob": float(prob * 100)}
            for cn, prob in zip(class_names, preds)
        ], key=lambda x: x["prob"], reverse=True)

        if predicted_prob < THRESHOLD:
            return render_template('index.html',
                                   predicted_class="Model bu görüntüyü yeterince güvenli tahmin edemedi.",
                                   predicted_prob=predicted_prob,
                                   class_probabilities=class_probabilities,
                                   show_result=True,
                                   is_unsure=True)
        else:
            return render_template('index.html',
                                   predicted_class=predicted_class,
                                   predicted_prob=predicted_prob,
                                   class_probabilities=class_probabilities,
                                   show_result=True,
                                   is_unsure=False)
    else:
        return render_template('index.html', show_result=False, is_unsure=False)


def translate_class_name(class_name):
    return CLASS_TRANSLATIONS.get(class_name, class_name)


if __name__ == '__main__':
    load_model_and_classes()
    app.run(debug=True)