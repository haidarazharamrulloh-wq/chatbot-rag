# Apa itu RAG (Retrieval-Augmented Generation)

RAG adalah teknik yang menggabungkan pencarian informasi (retrieval) dengan pembuatan jawaban (generation). Alih-alih menjawab hanya dari ingatan model, sistem RAG pertama-tama mencari potongan dokumen yang paling relevan dengan pertanyaan, lalu potongan itu diberikan ke model sebagai konteks untuk menyusun jawaban.

Tahapan utama RAG ada empat. Pertama, indexing: dokumen dipecah menjadi chunk kecil dan diubah menjadi representasi yang bisa dicari, misalnya vektor embedding atau TF-IDF. Kedua, retrieval: pertanyaan pengguna dicocokkan dengan chunk untuk menemukan yang paling relevan. Ketiga, augmentation: chunk hasil pencarian disisipkan ke dalam prompt. Keempat, generation: model bahasa menyusun jawaban berdasarkan konteks tersebut.

Keuntungan RAG adalah jawaban lebih akurat dan bisa ditelusur sumbernya, pengetahuan bisa diperbarui cukup dengan mengganti dokumen tanpa melatih ulang model, dan risiko halusinasi berkurang karena model menjawab dari dokumen yang nyata.

RAG cocok untuk chatbot dokumen perusahaan, tanya jawab dari PDF dan manual, asisten belajar dari materi kursus, dan customer support yang menjawab dari basis pengetahuan resmi.
