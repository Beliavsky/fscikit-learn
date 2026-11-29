program reference_tfidf_csr_driver
  use sklearn_feature_extraction_text,only:tfidf_transformer
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  implicit none
  type(tfidf_transformer)::model
  type(csr_matrix)::x,q,z
  real(dp),allocatable::dense(:,:),query(:,:),result(:,:),idf(:)
  integer::n,p,m,storage,use_idf,smooth,sublinear,norm,mode
  character(8),parameter::norms(3)=[character(8)::'none','l1','l2']
  read(*,*)n,p,m,storage,use_idf,smooth,sublinear,norm,mode
  model%use_idf=use_idf/=0;model%smooth_idf=smooth/=0;model%sublinear_tf=sublinear/=0;model%norm=norms(norm+1)
  if(storage==0)then
    allocate(dense(n,p),query(m,p));read(*,*)dense;read(*,*)query
  else
    call read_csr(x,n,p);call read_csr(q,m,p)
  end if
  if(mode==2)then
    allocate(idf(p));read(*,*)idf;model%idf_=idf
    if(storage==0)then
      result=model%transform(dense);call dump_dense('fit',result)
    else
      z=model%transform(x);call dump_csr('fit',z)
    end if
  else if(storage==0)then
    result=model%fit_transform(dense);call dump_dense('fit',result)
  else
    z=model%fit_transform(x);call dump_csr('fit',z)
  end if
  if(storage==0)then
    result=model%transform(query);call dump_dense('query',result)
  else
    z=model%transform(q);call dump_csr('query',z)
  end if
  if(mode==1)then
    model%use_idf=.false.
    if(storage==0)then
      call model%fit(dense);result=model%transform(query);call dump_dense('refit',result)
    else
      call model%fit(x);z=model%transform(q);call dump_csr('refit',z)
    end if
  end if
  if(allocated(model%idf_))then
    print *,'idf',size(model%idf_);write(*,'(*(ES26.17E3,1X))')model%idf_
  else
    print *,'idf',0;print *
  end if
contains
  subroutine read_csr(matrix,rows,cols)
    type(csr_matrix),intent(out)::matrix
    integer,intent(in)::rows,cols
    integer::nnz
    integer,allocatable::ptr(:),indices(:)
    real(dp),allocatable::data(:)
    read(*,*)nnz;allocate(ptr(rows+1),indices(nnz),data(nnz))
    read(*,*)ptr;read(*,*)indices;read(*,*)data
    matrix=csr_from_arrays(rows,cols,ptr,indices,data)
  end subroutine
  subroutine dump_csr(name,matrix)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::matrix
    print *,name,' S',matrix%n_rows,matrix%n_cols,matrix%nnz()
    print *,matrix%indptr-1;print *,matrix%indices-1;write(*,'(*(ES26.17E3,1X))')matrix%data
  end subroutine
  subroutine dump_dense(name,matrix)
    character(*),intent(in)::name
    real(dp),intent(in)::matrix(:,:)
    print *,name,' D',shape(matrix);write(*,'(*(ES26.17E3,1X))')reshape(matrix,[size(matrix)])
  end subroutine
end program
