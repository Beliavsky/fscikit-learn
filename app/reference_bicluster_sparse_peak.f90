program reference_bicluster_sparse_peak
  use sklearn_common,only:dp,require
  use sklearn_bicluster,only:spectral_coclustering
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  type(csr_matrix)::x
  type(csc_matrix)::columns
  type(spectral_coclustering)::model
  integer,parameter::n=160000,p=2048,width=4
  integer::i,j,k
  character(24)::solver,orientation
  call get_command_argument(1,solver);call get_command_argument(2,orientation)
  x%n_rows=n;x%n_cols=p
  allocate(x%indptr(n+1),x%indices(n*width),x%data(n*width));k=0;x%indptr(1)=1
  do i=1,n
    do j=1,width
      k=k+1;x%indices(k)=modulo(i*13+(i/17)*j*31+modulo(i,7)*j*j*19,p/width)+1+(j-1)*(p/width)
      x%data(k)=1+.2_dp*sin(real(i+j*3,dp))+.1_dp*j
    end do
    x%indptr(i+1)=k+1
  end do
  if(orientation=='wide')then
    columns=csc_from_csr(x)
    x%n_rows=p;x%n_cols=n;x%indptr=columns%indptr;x%indices=columns%indices;x%data=columns%data
    columns=csc_matrix()
  end if
  model%svd_method=solver;model%n_svd_vecs=8
  if(solver=='randomized')model%n_svd_vecs=2
  model%n_init=1;model%n_clusters=3
  call model%fit(x)
  call require(model%sparse_input_.and..not.allocated(model%normalized_data_),'large sparse fit must not retain dense input')
  call require(model%normalized_sparse_%nnz()==x%nnz(),'large sparse fit preserves active storage')
  call require(size(model%row_labels_)==x%n_rows.and.size(model%column_labels_)==x%n_cols,'large sparse fit returns both partitions')
  print '(a)','Spectral sparse bounded memory: PASS'
end program
