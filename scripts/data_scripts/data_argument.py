from src.utils.dataset_audio_utils import augment_noise_shift,augment_noise_stretch,augment_shift_pitch
import os

def main(input_dir, output_base_dir,noise_shift =True, noise_stretch =True ,shift_pitch =True):
    if noise_shift:
        output_dir = os.path.join(output_base_dir, "noise_shift")
        augment_noise_shift(input_dir=input_dir,output_dir=output_dir)

    if noise_stretch:
        output_dir = os.path.join(output_base_dir, "noise_stretch")
        augment_noise_stretch(input_dir=input_dir,output_dir=output_dir)
        
    if shift_pitch:
        output_dir = os.path.join(output_base_dir, "shift_pitch")
        augment_shift_pitch(input_dir=input_dir,output_dir=output_dir)

if __name__ == "__main__":
    main()