program reference_label_indicator_driver
  use sklearn_label_binarization,only:label_binarizer
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(label_binarizer)::model,copy
  type(csr_matrix)::s,t
  integer,allocatable::train(:,:),query(:,:),z(:,:),v(:),restored(:,:)
  real(dp),allocatable::scores(:,:)
  real(dp)::cut
  integer::n,p,m,q,negative,positive,sparse_output,score_width,has_cut,score_sparse,i
  read(*,*) n,p,m,q,negative,positive,sparse_output,score_width,has_cut,cut,score_sparse
  allocate(train(n,p),query(m,max(q,1)),scores(m,score_width))
  do i=1,n
    read(*,*) train(i,:)
  end do
  do i=1,m
    read(*,*) query(i,:)
  end do
  do i=1,m
    read(*,*) scores(i,:)
  end do
  model%neg_label=negative;model%pos_label=positive
  call model%fit(train);copy=model
  call emit('classes',model%classes_)
  call emit('type',[merge(1,0,model%y_type_=='multilabel-indicator')])
  if(sparse_output==1) then
    s=model%fit_transform_csr(train);call emit_sparse('fit',s)
    if(q==0) then
      s=copy%transform_csr(query(:,1))
    else
      s=copy%transform_csr(query)
    end if
    call emit_sparse('query',s);z=int(s%to_dense())
  else
    z=model%fit_transform(train);call emit('fit',reshape(z,[size(z)]))
    if(q==0) then
      z=copy%transform(query(:,1))
    else
      z=copy%transform(query)
    end if
    call emit('query',reshape(z,[size(z)]))
  end if
  call emit('shape',shape(z))
  if(copy%y_type_=='multilabel-indicator') then
    ! The vector query path may encode a binary column even after indicator fit;
    ! source inverse rejects that changed width. Test scores independently.
    if(score_sparse==1) then
      s=csr_from_dense(scores)
      if(has_cut==1) then
        restored=copy%inverse_transform_indicator(s,cut)
        t=copy%inverse_transform_indicator_csr(s,cut)
      else
        restored=copy%inverse_transform_indicator(s)
        t=copy%inverse_transform_indicator_csr(s)
      end if
    else
      if(has_cut==1) then
        restored=copy%inverse_transform_indicator(scores,cut)
        t=copy%inverse_transform_indicator_csr(scores,cut)
      else
        restored=copy%inverse_transform_indicator(scores)
        t=copy%inverse_transform_indicator_csr(scores)
      end if
    end if
    call emit('inverse',reshape(restored,[size(restored)]));call emit_sparse('inverse_csr',t)
    ! Integer overloads are independent from real/CSR score adapters.
    restored=copy%inverse_transform_indicator(train)
    t=copy%inverse_transform_indicator_csr(train)
    call emit('integer_inverse',reshape(restored,[size(restored)]));call emit_sparse('integer_csr',t)
  else
    if(has_cut==1) then
      v=copy%inverse_transform(scores,cut)
    else
      v=copy%inverse_transform(scores)
    end if
    call emit('inverse',v)
  end if
  call model%fit([9,7,9]);call emit('refit_classes',model%classes_)
  call emit('owned_classes',copy%classes_)
contains
  subroutine emit(name,values)
    character(*),intent(in)::name
    integer,intent(in)::values(:)
    write(*,'(a,*(1x,i0))') name,values
  end subroutine
  subroutine emit_sparse(name,matrix)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::matrix
    call emit(name//'_shape',[matrix%n_rows,matrix%n_cols])
    call emit(name//'_ptr',matrix%indptr);call emit(name//'_idx',matrix%indices)
    call emit(name//'_data',int(matrix%data))
  end subroutine
end program
