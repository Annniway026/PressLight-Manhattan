FROM cityflowproject/cityflow

WORKDIR /workspace

# install pip first
RUN pip install --upgrade pip

# install dependencies, set timeout to 300 seconds
RUN pip --default-timeout=300 install \
        numpy==1.15.4 \
        protobuf==3.19.6 \
        tensorflow==1.11.0 \
        keras==2.1.0 \
        networkx \
        pandas \
        matplotlib

COPY . .