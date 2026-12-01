# CIVE70110
\documentclass[12pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{setspace}
\usepackage{graphicx}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{lipsum}
\geometry{a4paper, margin=1in}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{xspace}
\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
\usepackage{hyperref}
\titleformat{\subsection}[runin]{}{}{0em}{\bfseries}

\title{Week 8 Tutorial: Short-Term Traffic Prediction using Machine Learning Tools}

\author{Dr Xuehao Zhai and Dr Fangce Guo}
\date{}

\setstretch{1.5}
\begin{document}

\singlespacing

\maketitle


\begin{center}
\textbf{Module:} CIVE70110 - Intelligent and Autonomous Transport %Event category: Computer Session

%\textbf{Groups:} CI MSc Transport; CI-H2UR.2-Transport

%\textbf{Room:} SKEM 208 - Munro Computer Room
\end{center}

\section*{Introduction}

\subsection*{Problem Description}

Short-term Prediction is the process of estimating the anticipated traffic conditions in the short-term future given historical and current traffic information. Making short-term traffic prediction accurate and robust is one of the key components for building Intelligent Transport System (ITS) applications, which can assist transportation network managers in devising advanced strategies for forecasting and mitigating network issues, thereby reducing network congestion.

\vspace{5pt}

Mathematically, the goal of short-term prediction is to build a mapping function to regress the traffic variables in the next several time steps based on the historical traffic sequence. A time step is a basic time interval of recording, and input features (e.g., vehicle volume, average vehicle speed) contain the traffic variables that happened in each time interval. Assuming the length of the historical traffic sequence is \(n\) and the number of future steps to predict is \(k\), then we can formulate a basic expression for the short-term prediction problem as follows:

\begin{equation}
\hat{X}_{t+1}, \cdots, \hat{X}_{t+k} =\mathcal{F}_{\theta}\left( X_{t-m+1}, \cdots, X_{t-1}, X_t\right)
\end{equation} 
where the parameters set of the prediction model are \(\theta\). 

\vspace{5pt}

\subsection*{Sliding Window Mechanism}

The sliding window mechanism is a critical process for extracting a fixed length of sequence from historical traffic data to make short-term predictions. This mechanism involves moving a fixed-size window across the traffic data sequence to capture and use specific segments of data for predicting future traffic conditions.

\vspace{5pt}

Formally, given a historical traffic sequence \(X_{t-m+1}, \ldots, X_{t-1}, X_t\), we define a sliding window of size \(n\) (\(n \leq m\)) that iteratively moves over the sequence one time step at a time. At each position, the window captures a sub-sequence \(X_{t-n+1}, \ldots, X_t\), which is used as the input for the prediction model to estimate traffic conditions for the next \(k\) steps. This process can be mathematically represented as:

\begin{equation}
\text{For each window position } p, \text{ where } t-m+1 \leq p \leq t-n+1:
\end{equation}
\begin{equation}
\mathcal{W}_p = \left( X_{p}, X_{p+1}, \cdots, X_{p+n-1} \right)
\end{equation}
\begin{equation}
\text{Predict } \hat{X}_{p+n}, \cdots, \hat{X}_{p+n+k-1} \text{ using } \mathcal{F}_{\theta}(\mathcal{W}_p)
\end{equation}

Through this mechanism, the model captures and leverages the temporal dependencies and patterns within the traffic data, which are essential for making accurate and robust short-term predictions. By training the model to minimize the prediction loss across various window positions and corresponding future time steps, we can enhance the model's ability to generalize and perform well on unseen data.

\subsection*{Temporal Modelling}

For a basic version of temporal deep learning, this mapping function \( \mathcal{F} \) contains (at least) a \textbf{temporal layer} and an \textbf{output layer}, as shown in Figure~\ref{fig:enter-label}. 

\begin{itemize}
    \item The \textbf{temporal layer} processes the input sequence \(X_t, X_{t-1}, \ldots, X_{t-n+1}\) into a hidden layer \( H \) with dimension of hidden size \(s\)  (\(H \in \mathbb{R}^s\)).
    \item The \textbf{output layer} (typically a full-connected layer) is used to transform \( H \) into a series of predictions of the traffic variables in \( k\) of future time steps \(\hat{X}_{t+1}, \ldots, \hat{X}_{t+k}\).
\end{itemize}

\begin{figure}[h]
    \centering
    \includegraphics[width=0.75\linewidth]{flow_chart_RNN.png}
    \caption{A simple framework of temporal models for multi-step prediction}
    \label{fig:enter-label}
\end{figure}

\vspace{5pt}

We train this framework to minimise the loss by optimising the parameter set $\theta$ (including weights and bias in each layer):

\begin{equation}
    \begin{aligned}
    \theta = \underset{\hat{\theta}}{\text{ argmin}} \text{ loss}(X, \hat{X})  
    \end{aligned}
\end{equation}

\section*{Tutorial Tasks}
The data and provided python scripts are available on the Blackboard.
\section*{Tasks}

\subsection*{Task 1: Exploring Sliding Windows}

\begin{enumerate}
    \item Begin by examining the structure and dimensions of the raw data contained within \texttt{data.csv}.
    \item Run the \texttt{preprocessing.py} script. Adjust the control parameters to save preprocessed files in the \texttt{.npz} format for different prediction steps (\texttt{output\_seq\_len}): 1, 3, and 6.
    \item Print and compare the dimensions of the subsets contained within these \texttt{.npz} files to observe how the dimensions change with varying \texttt{output\_seq\_len}.
\end{enumerate}

\subsection*{Task 2: Evaluating the LSTM Model}

\begin{enumerate}
    \item Employ the LSTM model for the task of prediction.
    \item Compare the performance outcomes for different prediction steps (\texttt{output\_seq\_len}) by examining accuracy tables and plotting line graphs.
    \item Discuss the reasons behind the observed performance variations as the \texttt{output\_seq\_len} is altered.
\end{enumerate}

\subsection*{Task 3: Comparing RNN, GRU, and LSTM Models}

\begin{enumerate}
    \item Compare the RNN, GRU, and LSTM models using the same prediction tasks.
    \item Analyze and compare the results, including accuracy tables and line graph visualisations, for each model.
    %\item Compare the prediction accuracy of different Determine which model demonstrates the best performance and discuss potential reasons for this outcome.
\end{enumerate}

\section*{Note}
\begin{itemize}
    \item In our tutorial, we only support the use of Spyder, the Anaconda IDE, which has been locally pre-installed on Imperial PCs.
    \item This example only provides a basic introduction to using machine learning models for short-term traffic prediction.
    \item If your Spyder environment does not have Torch installed, please run the command pip3 install torch.
\end{itemize}


\end{document}
