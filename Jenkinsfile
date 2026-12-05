pipeline{

    agent any

    stages{

        stage('Test python') {
            steps {
                bat '"C:\Users\Fatou Ndiaye\AppData\Local\Programs\Python\Python311\python.exe" -m pytest -v'
            }


        }
        stage('build docker') {
            steps{
                bat 'docker build -t exam-ml .'
            }
        }
    }
}